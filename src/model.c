#define _GNU_SOURCE
#include "model.h"
#include "gpu.h"
#include "pool.h"
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define ERR(...) do { snprintf(err, cap, __VA_ARGS__); return 1; } while (0)

static const gguf_tensor *find(const gguf_tensor *t, int n, const char *name) {
    for (int i = 0; i < n; i++) if (!strcmp(t[i].name, name)) return &t[i];
    return NULL;
}

/* looks up blk.<l>.<suffix> and checks type and shape (ne0, ne1; ne1 == 0 means 1-D) */
static const gguf_tensor *want(const gguf_tensor *t, int n, int l, const char *suffix, int type,
                               int64_t ne0, int64_t ne1, char *err, size_t cap) {
    char nm[96];
    if (l >= 0) snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix); else snprintf(nm, sizeof nm, "%s", suffix);
    const gguf_tensor *x = find(t, n, nm);
    if (!x) { snprintf(err, cap, "missing tensor %s", nm); return NULL; }
    int nd = ne1 ? 2 : 1;
    if (x->type != type || x->ne[0] != ne0 || (ne1 && x->ne[1] != ne1) || x->ne[2] != 1 || x->ne[3] != 1 ||
        x->n_dims != nd) {
        snprintf(err, cap, "tensor %s: expected %s [%lld%s%lld], got %s [%lld, %lld] (%d dims)", nm,
                 gguf_type_name(type), (long long)ne0, ne1 ? ", " : "", (long long)ne1, gguf_type_name(x->type),
                 (long long)x->ne[0], (long long)x->ne[1], x->n_dims);
        return NULL;
    }
    return x;
}

int lfm_plan_from_tensors(const gguf_tensor *t, int n, lfm_config *c, char *err, size_t cap) {
    memset(c, 0, sizeof *c);
    const gguf_tensor *emb = find(t, n, "token_embd.weight");
    if (!emb) ERR("missing tensor token_embd.weight");
    if (emb->type != GT_Q6_K && emb->type != GT_Q8_0) ERR("token_embd.weight must be Q6_K or Q8_0 (got %s)", gguf_type_name(emb->type));
    if (emb->n_dims != 2) ERR("token_embd.weight must be 2-D");
    c->n_embd = (int)emb->ne[0]; c->n_vocab = (int)emb->ne[1];
    if (c->n_embd % 256 || c->n_embd <= 0 || c->n_vocab <= 0) ERR("bad embedding shape");

    int L = 0; char nm[96];
    for (;; L++) {
        snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", L);
        if (!find(t, n, nm)) break;
    }
    if (L == 0 || L > LFM_MAX_LAYERS) ERR("layer count %d out of range", L);
    c->n_layer = L;

    snprintf(nm, sizeof nm, "blk.0.ffn_gate.weight");
    const gguf_tensor *fg = find(t, n, nm);
    if (!fg || fg->n_dims != 2) ERR("blk.0.ffn_gate.weight missing or not 2-D");
    c->n_ff = (int)fg->ne[1];
    if (c->n_ff % QK) ERR("n_ff %d not a multiple of %d", c->n_ff, QK);

    const int E = c->n_embd, FF = c->n_ff;
    int first_attn = -1;
    for (int l = 0; l < L; l++) {
        snprintf(nm, sizeof nm, "blk.%d.shortconv.in_proj.weight", l);
        int is_conv = find(t, n, nm) != NULL;
        snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", l);
        int is_attn = find(t, n, nm) != NULL;
        if (is_conv == is_attn) ERR("layer %d must be exactly one of conv/attention", l);
        c->kind[l] = is_conv ? L_CONV : L_ATTN;
        if (is_attn && first_attn < 0) first_attn = l;
    }
    if (first_attn < 0) ERR("model has no attention layers");
    {
        snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", first_attn);
        const gguf_tensor *qn = find(t, n, nm);
        if (!qn) ERR("missing %s", nm);
        c->head_dim = (int)qn->ne[0];
        snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", first_attn);
        const gguf_tensor *q = find(t, n, nm);
        snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", first_attn);
        const gguf_tensor *k = find(t, n, nm);
        if (!q || !k || c->head_dim <= 0 || q->ne[1] % c->head_dim || k->ne[1] % c->head_dim) ERR("bad attention shapes");
        c->n_head = (int)(q->ne[1] / c->head_dim);
        c->n_kv_head = (int)(k->ne[1] / c->head_dim);
        if (c->n_kv_head < 1 || c->n_head % c->n_kv_head) ERR("n_head %d not a multiple of n_kv_head %d", c->n_head, c->n_kv_head);
        if (c->head_dim % 2) ERR("odd head_dim");
    }
    for (int l = 0; l < L; l++)
        if (c->kind[l] == L_CONV) {
            const gguf_tensor *cv = find(t, n, (snprintf(nm, sizeof nm, "blk.%d.shortconv.conv.weight", l), nm));
            if (!cv) ERR("missing %s", nm);
            c->conv_k = (int)cv->ne[0];
            break;
        }
    const int H = c->n_head, KV = c->n_kv_head, D = c->head_dim, K = c->conv_k;
    if (!want(t, n, -1, "output_norm.weight", GT_F32, E, 0, err, cap)) return 1;
    const gguf_tensor *rf = want(t, n, -1, "rope_freqs.weight", GT_F32, D / 2, 0, err, cap);
    if (!rf) return 1;
    c->n_rope_freqs = (int)rf->ne[0];

    for (int l = 0; l < L; l++) {
        if (!want(t, n, l, "attn_norm.weight", GT_F32, E, 0, err, cap) ||
            !want(t, n, l, "post_attention_norm.weight", GT_F32, E, 0, err, cap) ||
            !want(t, n, l, "ffn_norm.weight", GT_F32, E, 0, err, cap) ||
            !want(t, n, l, "post_ffw_norm.weight", GT_F32, E, 0, err, cap)) return 1;
        const char *lnames[3] = { "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" };
        int64_t lne0[3] = { E, E, FF }, lne1[3] = { FF, FF, E };
        for (int k = 0; k < 3; k++) {
            snprintf(nm, sizeof nm, "blk.%d.%s", l, lnames[k]);
            const gguf_tensor *wt = find(t, n, nm);
            int ty = wt ? wt->type : GT_Q4_0;
            if (ty != GT_Q4_0 && ty != GT_Q8_0) ty = GT_Q4_0;
            if (!want(t, n, l, lnames[k], ty, lne0[k], lne1[k], err, cap)) return 1;
        }
        if (c->kind[l] == L_CONV) {
            if (!want(t, n, l, "shortconv.conv.weight", GT_F32, K, E, err, cap)) return 1;
            const char *cnames[2] = { "shortconv.in_proj.weight", "shortconv.out_proj.weight" };
            int64_t cne1[2] = { 3 * (int64_t)E, E };
            for (int k = 0; k < 2; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, cnames[k]);
                const gguf_tensor *wt = find(t, n, nm);
                int ty = wt ? wt->type : GT_Q4_0;
                if (ty != GT_Q4_0 && ty != GT_Q8_0) ty = GT_Q4_0;
                if (!want(t, n, l, cnames[k], ty, E, cne1[k], err, cap)) return 1;
            }
        } else {
            const char *anames[5] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight" };
            int64_t ane0[5] = { E, E, E, (int64_t)H * D, E };
            int64_t ane1[5] = { (int64_t)H * D, (int64_t)KV * D, (int64_t)KV * D, E, H };
            for (int k = 0; k < 5; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, anames[k]);
                const gguf_tensor *wt = find(t, n, nm);
                int ty = wt ? wt->type : GT_Q4_0;
                if (ty != GT_Q4_0 && ty != GT_Q8_0) ty = GT_Q4_0;
                if (!want(t, n, l, anames[k], ty, ane0[k], ane1[k], err, cap)) return 1;
            }
            if (!want(t, n, l, "attn_q_norm.weight", GT_F32, D, 0, err, cap) ||
                !want(t, n, l, "attn_k_norm.weight", GT_F32, D, 0, err, cap)) return 1;
        }
    }
    /* Defaults for values that tensor shapes cannot tell us. */
    c->n_ctx = 128000;
    c->eps = 1e-5f;
    c->rope_base = 1000000.0f;
    c->rope_base_swa = 10000.0f;
    int a = 0;
    for (int l = 0; l < L; l++)
        if (c->kind[l] == L_ATTN) { c->window[l] = (a % 2 == 1) ? 256 : 0; a++; }
    return 0;
}

void lfm_config_apply_metadata(lfm_config *c, const gguf_file *g) {
    char arch[64] = "";
    if (!gguf_get_str(g, "general.architecture", arch, sizeof arch)) return;
    char key[160]; float f; uint32_t u = 256;
    snprintf(key, sizeof key, "%s.context_length", arch);
    if (gguf_get_u32(g, key, &u) && u > 0 && u <= (1u << 20)) { c->n_ctx = (int)u; c->ctx_from_meta = 1; }
    snprintf(key, sizeof key, "%s.attention.layer_norm_rms_epsilon", arch);
    if (gguf_get_f32(g, key, &f) && f > 0 && f < 1e-2f) { c->eps = f; c->eps_from_meta = 1; }
    snprintf(key, sizeof key, "%s.rope.freq_base", arch);
    if (gguf_get_f32(g, key, &f) && f > 1.0f) { c->rope_base = f; c->base_from_meta = 1; }
    snprintf(key, sizeof key, "%s.rope.freq_base_swa", arch);
    if (gguf_get_f32(g, key, &f) && f > 1.0f) { c->rope_base_swa = f; c->base_swa_from_meta = 1; }
    snprintf(key, sizeof key, "%s.attention.sliding_window", arch);
    if (gguf_get_u32(g, key, &u) && u > 0 && u < (1u << 20)) {
        for (int l = 0; l < c->n_layer; l++) if (c->kind[l] == L_ATTN && c->window[l]) c->window[l] = (int)u;
        c->window_from_meta = 1;
    } else u = 256;
    snprintf(key, sizeof key, "%s.attention.sliding_window_pattern", arch);
    const gguf_kv *pat = gguf_find_kv(g, key);
    if (pat && pat->type == GV_ARR && (pat->arr_type == GV_BOOL || pat->arr_type == GV_U8 || pat->arr_type == GV_I8) &&
        pat->arr_n == (uint64_t)c->n_layer) {
        for (int l = 0; l < c->n_layer; l++)
            c->window[l] = (c->kind[l] == L_ATTN && pat->val[l]) ? (int)u : 0;
        c->swa_pattern_from_meta = 1;
    }
}

static qmat mk(const gguf_file *g, int l, const char *suffix) {
    char nm[96]; snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
    const gguf_tensor *t = gguf_find_tensor(g, nm);
    qmat m = { t ? t->data : NULL, NULL, NULL, NULL, t ? (int)t->ne[0] : 0, t ? (int)t->ne[1] : 0, t ? t->type : GT_Q4_0 };
    return m;
}
static const float *vec(const gguf_file *g, int l, const char *suffix) {
    char nm[96]; snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
    const gguf_tensor *t = gguf_find_tensor(g, nm);
    return t ? (const float *)t->data : NULL;
}

static void qmat_rp_strides(const qmat *qm, size_t *qs_per_g, size_t *d_per_g, size_t *f16_per_fg) {
    size_t nb = (size_t)(qm->in / QK);
    if (f16_per_fg) *f16_per_fg = nb * 128;
    switch (qm->type) {
    case GT_Q8_0: *qs_per_g = nb * 256; *d_per_g = nb * 8;  break;
    case GT_Q4_1: *qs_per_g = nb * 128; *d_per_g = nb * 16; break;
    case GT_Q5_K: *qs_per_g = nb * 160; *d_per_g = nb * 10; break;
    default:      *qs_per_g = nb * 128; *d_per_g = nb * 8;  break; /* GT_Q4_0 */
    }
}

static void qmat_accum_bytes(const qmat *qm, size_t *qs_bytes, size_t *d_u16, size_t *f16_gb) {
    if (!qm->w) return;
    size_t qs_g, d_g, f16_g;
    qmat_rp_strides(qm, &qs_g, &d_g, &f16_g);
    size_t groups = (size_t)((qm->out + 7) / 8);
    *qs_bytes += groups * qs_g;
    *d_u16    += groups * d_g;
    *f16_gb   += (size_t)(((qm->out + 127) / 128) * 16) * (size_t)(qm->in / QK);
}

static void repack_qmat_slice(const qmat *qm, int row0, int rows, uint8_t *qs, uint16_t *d, uint32_t *fp16_b) {
    int nb = qm->in / QK;
    switch (qm->type) {
    case GT_Q8_0: {
        const block_q8_0 *src = (const block_q8_0 *)qm->w + (size_t)row0 * nb;
        repack_q8_0(src, nb, rows, qs, d);
        if (fp16_b) repack_q8_0_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_Q4_1: {
        const block_q4_1 *src = (const block_q4_1 *)qm->w + (size_t)row0 * nb;
        repack_q4_1(src, nb, rows, qs, d);
        if (fp16_b) repack_q4_1_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_Q5_K: {
        const block_q5_K *src = (const block_q5_K *)qm->w + (size_t)row0 * (nb / 8);
        repack_q5_K(src, nb, rows, qs, d);
        if (fp16_b) repack_q5_K_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    default: {
        const block_q4_0 *src = (const block_q4_0 *)qm->w + (size_t)row0 * nb;
        repack_q4_0(src, nb, rows, qs, d);
        if (fp16_b) repack_q4_0_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    }
}

typedef struct { qmat *qm; uint8_t *qs; uint16_t *d; uint32_t *fp16_b; int groups; } rp_entry;
typedef struct { rp_entry *ent; int n_ent, total_groups; pool *p; } rp_ctx;

static void repack_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    rp_ctx *rc = c;
    int lo, hi;
    while (pool_next_guided(rc->p, rc->total_groups, 64, 8, &lo, &hi)) {
        int base = 0, ei = 0;
        for (int g = lo; g < hi;) {
            while (g >= base + rc->ent[ei].groups) { base += rc->ent[ei].groups; ei++; }
            const rp_entry *e = &rc->ent[ei];
            const qmat *qm = e->qm;
            int g0 = g - base, take = e->groups - g0;
            if (hi - g < take) take = hi - g;
            int row0 = g0 * 8, rows = qm->out - row0;
            if (rows > take * 8) rows = take * 8;
            size_t qs_g, d_g;
            qmat_rp_strides(qm, &qs_g, &d_g, NULL);
            repack_qmat_slice(qm, row0, rows, e->qs + (size_t)g0 * qs_g, e->d + (size_t)g0 * d_g, e->fp16_b);
            g += take;
        }
    }
}

static void qmat_plan_repack(qmat *qm, uint8_t **qs_p, uint16_t **d_p, uint32_t **f16_p, rp_entry *ent, int *n_ent, int *tot_grp) {
    if (!qm->w) return;
    int nb = qm->in / QK, groups = (qm->out + 7) / 8;
    int f16_groups = ((qm->out + 127) / 128) * 16;
    size_t qs_g, d_g;
    qmat_rp_strides(qm, &qs_g, &d_g, NULL);
    qm->qs = *qs_p; qm->d = *d_p;
    qm->fp16_b = (f16_p && *f16_p) ? *f16_p : NULL;
    ent[*n_ent] = (rp_entry){ qm, *qs_p, *d_p, (uint32_t *)qm->fp16_b, groups };
    (*n_ent)++;
    *tot_grp += groups;
    *qs_p += (size_t)groups * qs_g;
    *d_p  += (size_t)groups * d_g;
    if (f16_p && *f16_p) *f16_p += (size_t)f16_groups * nb * 128;
}

int lfm_model_open(lfm_model *m, const char *path, char *err, size_t cap) {
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->gguf, path, err, cap)) return 1;
    m->owns_gguf = 1;
    if (lfm_plan_from_tensors(m->gguf.tensors, (int)m->gguf.n_tensors, &m->cfg, err, cap)) { gguf_close(&m->gguf); return 1; }
    lfm_config_apply_metadata(&m->cfg, &m->gguf);
    if (m->gguf.size >= (1u << 20)) madvise((void *)m->gguf.map, m->gguf.size, MADV_WILLNEED);
    const gguf_file *g = &m->gguf;
    size_t total_qs_bytes = 0, total_d_u16 = 0, total_f16_gb = 0;
    int n_conv = 0;
    for (int l = 0; l < m->cfg.n_layer; l++) {
        lfm_layer *y = &m->layer[l];
        y->attn_norm = vec(g, l, "attn_norm.weight");
        y->post_attn_norm = vec(g, l, "post_attention_norm.weight");
        y->ffn_norm = vec(g, l, "ffn_norm.weight");
        y->post_ffn_norm = vec(g, l, "post_ffw_norm.weight");
        y->ffn_gate = mk(g, l, "ffn_gate.weight"); y->ffn_up = mk(g, l, "ffn_up.weight"); y->ffn_down = mk(g, l, "ffn_down.weight");
        qmat_accum_bytes(&y->ffn_gate, &total_qs_bytes, &total_d_u16, &total_f16_gb);
        qmat_accum_bytes(&y->ffn_up,   &total_qs_bytes, &total_d_u16, &total_f16_gb);
        qmat_accum_bytes(&y->ffn_down, &total_qs_bytes, &total_d_u16, &total_f16_gb);
        if (m->cfg.kind[l] == L_CONV) {
            y->in_proj = mk(g, l, "shortconv.in_proj.weight"); y->out_proj = mk(g, l, "shortconv.out_proj.weight");
            y->conv = vec(g, l, "shortconv.conv.weight");
            qmat_accum_bytes(&y->in_proj,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->out_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            n_conv++;
        } else {
            y->q = mk(g, l, "attn_q.weight"); y->k = mk(g, l, "attn_k.weight"); y->v = mk(g, l, "attn_v.weight");
            y->o = mk(g, l, "attn_output.weight"); y->gate = mk(g, l, "attn_gate.weight");
            y->q_norm = vec(g, l, "attn_q_norm.weight"); y->k_norm = vec(g, l, "attn_k_norm.weight");
            qmat_accum_bytes(&y->q,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->k,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->v,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->o,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->gate, &total_qs_bytes, &total_d_u16, &total_f16_gb);
        }
    }
    size_t qs_bytes = ((total_qs_bytes ? total_qs_bytes : 64) + 4095) & ~(size_t)4095;
    size_t d_bytes  = ((total_d_u16 ? total_d_u16 * sizeof(uint16_t) : 64) + 4095) & ~(size_t)4095;
    size_t raw_bytes = qs_bytes + d_bytes;
    size_t align = raw_bytes >= (1u << 21) ? (1u << 21) : 64;
    size_t alloc_bytes = align == (1u << 21) ? ((raw_bytes + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : raw_bytes;
    void *slab = lfm_gpu_alloc_host(alloc_bytes, align, &m->repack_is_gpu);
    if (!slab) {
        gguf_close(&m->gguf); ERR("out of memory repacking Q4_0 weights");
    }
    m->repack_buf = slab;
    m->repack_bytes = alloc_bytes;
    m->repack_qs = (uint8_t *)slab;
    m->repack_d  = (uint16_t *)((uint8_t *)slab + qs_bytes);

    size_t f16_bytes = ((total_f16_gb ? total_f16_gb * 128 * sizeof(uint32_t) : 64) + 4095) & ~(size_t)4095;
    size_t f16_align = f16_bytes >= (1u << 21) ? (1u << 21) : 64;
    size_t f16_alloc = f16_align == (1u << 21) ? ((f16_bytes + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : f16_bytes;
    if (m->repack_is_gpu) {
        m->fp16_b_buf = (uint32_t *)lfm_gpu_alloc_host(f16_alloc, f16_align, &m->fp16_b_is_gpu);
        m->fp16_b_bytes = f16_alloc;
        if (m->fp16_b_buf) memset(m->fp16_b_buf, 0, f16_alloc);
    }

    if (n_conv > 0) {
        const int E = m->cfg.n_embd, K = m->cfg.conv_k;
        void *cb = NULL;
        if (posix_memalign(&cb, 64, (size_t)n_conv * K * E * sizeof(float))) {
            lfm_model_close(m); ERR("out of memory transposing conv weights");
        }
        m->conv_buf = cb;
        int ci = 0;
        for (int l = 0; l < m->cfg.n_layer; l++) {
            if (m->cfg.kind[l] != L_CONV) continue;
            float *dst = m->conv_buf + (size_t)ci * K * E;
            const float *src = m->layer[l].conv;
            for (int ch = 0; ch < E; ch++)
                for (int k = 0; k < K; k++)
                    dst[(size_t)k * E + ch] = src[(size_t)ch * K + k];
            m->layer[l].conv_t = dst;
            ci++;
        }
    }

    rp_entry *ent = malloc(sizeof(rp_entry) * (size_t)(m->cfg.n_layer * 8 + 1));
    if (!ent) { lfm_model_close(m); ERR("out of memory"); }
    int n_ent = 0, tot_grp = 0;
    uint8_t *qs_cur = m->repack_qs; uint16_t *d_cur = m->repack_d;
    uint32_t *f16_cur = m->fp16_b_buf;
    for (int l = 0; l < m->cfg.n_layer; l++) {
        lfm_layer *y = &m->layer[l];
        qmat_plan_repack(&y->ffn_gate, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
        qmat_plan_repack(&y->ffn_up,   &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
        qmat_plan_repack(&y->ffn_down, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
        if (m->cfg.kind[l] == L_CONV) {
            qmat_plan_repack(&y->in_proj,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
            qmat_plan_repack(&y->out_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
        } else {
            qmat_plan_repack(&y->q,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
            qmat_plan_repack(&y->k,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
            qmat_plan_repack(&y->v,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
            qmat_plan_repack(&y->o,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
            qmat_plan_repack(&y->gate, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
        }
    }
    int rth = tot_grp >= 65536 ? pool_default_threads() : 1;
    pool *rp = pool_create(rth, 0);
    if (rp) {
        rp_ctx rc = { ent, n_ent, tot_grp, rp };
        pool_run(rp, repack_job, &rc);
        pool_destroy(rp);
    } else {
        for (int i = 0; i < n_ent; i++)
            repack_qmat_slice(ent[i].qm, 0, ent[i].qm->out, ent[i].qs, ent[i].d, ent[i].fp16_b);
    }
    free(ent);

    const gguf_tensor *emb_t = gguf_find_tensor(g, "token_embd.weight");
    m->embd = emb_t->data;
    m->embd_type = emb_t->type;
    m->out_norm = (const float *)gguf_find_tensor(g, "output_norm.weight")->data;
    m->rope_freqs = (const float *)gguf_find_tensor(g, "rope_freqs.weight")->data;

    {
        const int E = m->cfg.n_embd, K = m->cfg.conv_k, D = m->cfg.head_dim;
        size_t n_floats = (size_t)E;
        for (int l = 0; l < m->cfg.n_layer; l++) {
            n_floats += 4 * (size_t)E;
            if (m->cfg.kind[l] == L_CONV) n_floats += (size_t)K * E;
            else n_floats += 2 * (size_t)D;
        }
        float *vb = (float *)lfm_gpu_alloc_host(n_floats * sizeof(float), 4096, &m->vec_is_gpu);
        if (vb) {
            m->vec_buf = vb;
            float *cur = vb;
            #define COPY_VEC(ptr, len) do { \
                memcpy(cur, (ptr), (size_t)(len) * sizeof(float)); \
                (ptr) = cur; \
                cur += (len); \
            } while (0)
            COPY_VEC(m->out_norm, E);
            for (int l = 0; l < m->cfg.n_layer; l++) {
                lfm_layer *y = &m->layer[l];
                COPY_VEC(y->attn_norm, E);
                COPY_VEC(y->post_attn_norm, E);
                COPY_VEC(y->ffn_norm, E);
                COPY_VEC(y->post_ffn_norm, E);
                if (m->cfg.kind[l] == L_CONV) {
                    COPY_VEC(y->conv, K * E);
                } else {
                    COPY_VEC(y->q_norm, D);
                    COPY_VEC(y->k_norm, D);
                }
            }
            #undef COPY_VEC
        }
    }
    return 0;
}

void lfm_model_close(lfm_model *m) {
    lfm_gpu_free_host(m->repack_buf, m->repack_is_gpu);
    if (m->fp16_b_buf) lfm_gpu_free_host(m->fp16_b_buf, m->fp16_b_is_gpu);
    if (m->vec_buf) lfm_gpu_free_host(m->vec_buf, m->vec_is_gpu);
    free(m->conv_buf);
    if (m->owns_gguf) gguf_close(&m->gguf);
    memset(m, 0, sizeof *m);
}

size_t lfm_model_weight_bytes(const lfm_model *m) {
    size_t s = 0;
    for (uint64_t i = 0; i < m->gguf.n_tensors; i++) s += m->gguf.tensors[i].nbytes;
    return s;
}

void lfm_model_describe(const lfm_model *m, FILE *out) {
    const lfm_config *c = &m->cfg;
    int nc = 0, ns = 0, ng = 0;
    for (int l = 0; l < c->n_layer; l++) {
        if (c->kind[l] == L_CONV) nc++; else if (c->window[l]) ns++; else ng++;
    }
    fprintf(out, "layers=%d (conv=%d swa=%d global=%d) embd=%d ff=%d vocab=%d ctx=%d heads=%d kv_heads=%d head_dim=%d conv_k=%d\n",
            c->n_layer, nc, ns, ng, c->n_embd, c->n_ff, c->n_vocab, c->n_ctx, c->n_head, c->n_kv_head, c->head_dim, c->conv_k);
    fprintf(out, "weights: %.1f MiB\n", (double)lfm_model_weight_bytes(m) / 1048576.0);
    fprintf(out, "eps=%g (%s)  rope_base=%g (%s)  rope_base_swa=%g (%s)\n",
            c->eps, c->eps_from_meta ? "metadata" : "ASSUMED",
            c->rope_base, c->base_from_meta ? "metadata" : "ASSUMED",
            c->rope_base_swa, c->base_swa_from_meta ? "metadata" : "ASSUMED");
    fprintf(out, "swa/global layer assignment: %s\n  ",
            c->swa_pattern_from_meta ? "metadata" : "ASSUMED (alternating global,swa over attention layers; not in tensor shapes)");
    for (int l = 0; l < c->n_layer; l++)
        fprintf(out, "%d:%s ", l, c->kind[l] == L_CONV ? "conv" : c->window[l] ? "swa" : "glob");
    fputc('\n', out);
}
