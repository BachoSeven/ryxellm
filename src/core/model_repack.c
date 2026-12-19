#include "model_int.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static void evict_gguf_range(const gguf_file *g, const void *ptr, size_t nbytes) {
    const char *env = getenv("XELLM_EVICT_GGUF");
    if (env && *env == '0') return;
    if (!g || !ptr || nbytes < 65536) return;
    const uint8_t *p = (const uint8_t *)ptr;
    if (g->shards && g->n_shards > 0) {
        for (int s = 0; s < g->n_shards; s++) {
            const uint8_t *lo = g->shards[s].map;
            const uint8_t *hi = lo + g->shards[s].size;
            if (p >= lo && p <= hi && nbytes <= (size_t)(hi - p)) {
                uintptr_t a = ((uintptr_t)p + 4095u) & ~(uintptr_t)4095u;
                uintptr_t b = ((uintptr_t)(p + nbytes)) & ~(uintptr_t)4095u;
                if (b > a) madvise((void *)a, (size_t)(b - a), MADV_DONTNEED);
                return;
            }
        }
        return;
    }
    if (!g->map || !g->size) return;
    const uint8_t *map_lo = g->map, *map_hi = g->map + g->size;
    if (p < map_lo || p > map_hi || nbytes > (size_t)(map_hi - p)) return;
    uintptr_t a = ((uintptr_t)p + 4095u) & ~(uintptr_t)4095u;
    uintptr_t b = ((uintptr_t)(p + nbytes)) & ~(uintptr_t)4095u;
    if (b > a) madvise((void *)a, (size_t)(b - a), MADV_DONTNEED);
}

void xellm_evict_repacked_qmat(const gguf_file *g, const qmat *qm, const void *keep1) {
    if (!qm || !qm->w || !qm->qs || !qm->d || qm->w == keep1) return;
    size_t nbytes = (size_t)qm->out * gguf_row_bytes(qm->type, qm->in);
    evict_gguf_range(g, qm->w, nbytes);
}

void xellm_evict_repacked_qexps(const gguf_file *g, const qexps *qe) {
    if (!qe || !qe->w || !qe->rp_qs || !qe->rp_d) return;
    if (qe->type == GT_IQ4_NL) return;
    size_t nbytes = (size_t)qe->n_exp * qe->expert_bytes;
    evict_gguf_range(g, qe->w, nbytes);
}


static void qmat_rp_strides(const qmat *qm, size_t *qs_per_g, size_t *d_per_g, size_t *f16_per_fg) {
    size_t nb = (size_t)(qm->in / QK);
    if (f16_per_fg) *f16_per_fg = nb * 128;
    switch (qm->type) {
    case GT_Q8_0:   *qs_per_g = nb * 256; *d_per_g = nb * 8;        break;
    case GT_BF16:   *qs_per_g = nb * QK * 8 * sizeof(uint16_t); *d_per_g = 0; break;
    case GT_Q4_1:   *qs_per_g = nb * 128; *d_per_g = nb * 16;       break;
    case GT_Q4_K:   *qs_per_g = nb * 128; *d_per_g = nb * 16;       break;
    case GT_Q5_K:   *qs_per_g = nb * 160; *d_per_g = nb * 10;       break;
    case GT_Q6_K:   *qs_per_g = nb * 256; *d_per_g = (nb / 8) * 72; break;
    case GT_PTQ1_0: *qs_per_g = nb * 64;  *d_per_g = (nb / 4) * 8;  break;
    case GT_NVFP4:  *qs_per_g = nb * 128; *d_per_g = nb * 8;        break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: *qs_per_g = nb * 128; *d_per_g = nb * 8;        break;
    default:        *qs_per_g = nb * 128; *d_per_g = nb * 8;        break; /* GT_Q4_0 */
    }
}

void xellm_qmat_accum_bytes(const qmat *qm, size_t *qs_bytes, size_t *d_u16, size_t *f16_gb) {
    if (!qm->w) return;
    size_t qs_g, d_g, f16_g;
    qmat_rp_strides(qm, &qs_g, &d_g, &f16_g);
    size_t groups = (size_t)((qm->out + 7) / 8);
    *qs_bytes += groups * qs_g;
    *d_u16    += groups * d_g;
    *f16_gb   += (size_t)(((qm->out + 127) / 128) * 16) * (size_t)(qm->in / QK);
}

void xellm_repack_qmat_slice(const qmat *qm, int row0, int rows, uint8_t *qs, uint16_t *d, uint32_t *fp16_b) {
    int nb = qm->in / QK;
    switch (qm->type) {
    case GT_Q8_0: {
        const block_q8_0 *src = (const block_q8_0 *)qm->w + (size_t)row0 * nb;
        repack_q8_0(src, nb, rows, qs, d);
        if (fp16_b) repack_q8_0_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_BF16: {
        const uint16_t *src = (const uint16_t *)qm->w + (size_t)row0 * qm->in;
        memcpy(qs, src, (size_t)rows * qm->in * sizeof(uint16_t));
        int pad_rows = ((rows + 7) & ~7) - rows;
        if (pad_rows > 0) {
            memset(qs + (size_t)rows * qm->in * sizeof(uint16_t), 0,
                   (size_t)pad_rows * qm->in * sizeof(uint16_t));
        }
        break;
    }
    case GT_Q4_1: {
        const block_q4_1 *src = (const block_q4_1 *)qm->w + (size_t)row0 * nb;
        repack_q4_1(src, nb, rows, qs, d);
        if (fp16_b) repack_q4_1_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_Q4_K: {
        const block_q4_K *src = (const block_q4_K *)qm->w + (size_t)row0 * (nb / 8);
        repack_q4_K(src, nb, rows, qs, d);
        break;
    }
    case GT_IQ4_NL: {
        const block_q4_0 *src = (const block_q4_0 *)qm->w + (size_t)row0 * nb;
        repack_q4_0(src, nb, rows, qs, d);
        break;
    }
    case GT_IQ4_XS: {
        const block_iq4_xs *src = (const block_iq4_xs *)qm->w + (size_t)row0 * (nb / 8);
        repack_iq4_xs(src, nb, rows, qs, d);
        break;
    }
    case GT_Q5_K: {
        const block_q5_K *src = (const block_q5_K *)qm->w + (size_t)row0 * (nb / 8);
        repack_q5_K(src, nb, rows, qs, d);
        if (fp16_b) repack_q5_K_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_Q6_K: {
        const block_q6_K *src = (const block_q6_K *)qm->w + (size_t)row0 * (nb / 8);
        repack_q6_K(src, nb, rows, qs, d);
        break;
    }
    case GT_PTQ1_0: {
        const block_ptq1_0 *src = (const block_ptq1_0 *)qm->w + (size_t)row0 * (nb / 4);
        repack_ptq1_0(src, nb, rows, qs, d);
        break;
    }
    case GT_NVFP4: {
        const block_nvfp4 *src = (const block_nvfp4 *)qm->w + (size_t)row0 * (nb / 2);
        repack_nvfp4(src, nb / 2, rows, qs, d);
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

void xellm_repack_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    repack_ctx *rc = c;
    int lo, hi;
    while (pool_next_guided(rc->pool, rc->total_groups, 64, 8, &lo, &hi)) {
        int base = 0, ei = 0;
        for (int g = lo; g < hi;) {
            while (g >= base + rc->ent[ei].groups) { base += rc->ent[ei].groups; ei++; }
            const repack_entry *e = &rc->ent[ei];
            const qmat *qm = e->qm;
            int g0 = g - base, take = e->groups - g0;
            if (hi - g < take) take = hi - g;
            int row0 = g0 * 8, rows = qm->out - row0;
            if (rows > take * 8) rows = take * 8;
            size_t qs_g, d_g;
            qmat_rp_strides(qm, &qs_g, &d_g, NULL);
            xellm_repack_qmat_slice(qm, row0, rows, e->qs + (size_t)g0 * qs_g, e->d + (size_t)g0 * d_g, e->fp16_b);
            g += take;
            size_t done = __atomic_add_fetch(&rc->done_groups, (size_t)take, __ATOMIC_RELAXED);
            (void)done;
            if (rc->cb && !__atomic_exchange_n(&rc->cb_busy, 1, __ATOMIC_ACQUIRE)) {
                size_t cur_done = __atomic_load_n(&rc->done_groups, __ATOMIC_RELAXED);
                rc->cb(rc->cb_user, "repack", cur_done, (size_t)rc->total_groups);
                __atomic_store_n(&rc->cb_busy, 0, __ATOMIC_RELEASE);
            }
        }
    }
}

void xellm_qmat_plan_repack(qmat *qm, uint8_t **qs_p, uint16_t **d_p, uint32_t **f16_p, repack_entry *ent, int *n_ent, int *tot_grp) {
    if (!qm->w) return;
    int nb = qm->in / QK, groups = (qm->out + 7) / 8;
    int f16_groups = ((qm->out + 127) / 128) * 16;
    size_t qs_g, d_g;
    qmat_rp_strides(qm, &qs_g, &d_g, NULL);
    qm->qs = *qs_p; qm->d = *d_p;
    qm->fp16_b = (qm->type != GT_PTQ1_0 && f16_p && *f16_p) ? *f16_p : NULL;
    ent[*n_ent] = (repack_entry){ qm, *qs_p, *d_p, (uint32_t *)qm->fp16_b, groups };
    (*n_ent)++;
    *tot_grp += groups;
    *qs_p += (size_t)groups * qs_g;
    *d_p  += (size_t)groups * d_g;
    if (qm->type != GT_PTQ1_0 && f16_p && *f16_p) *f16_p += (size_t)f16_groups * nb * 128;
}

int xellm_qexps_rp_supported(int type) {
    return type == GT_NVFP4 || type == GT_Q8_0 || type == GT_Q4_0 || type == GT_IQ4_NL;
}

void xellm_qexps_rp_strides(const qexps *qe, size_t *qs_stride_out, size_t *d_stride_out) {
    size_t nb = (size_t)(qe->in / QK);
    size_t groups = (size_t)((qe->out + 7) / 8);
    size_t qs_g = nb * (qe->type == GT_Q8_0 ? 256u : 128u);
    size_t d_g  = nb * 8u;
    *qs_stride_out = groups * qs_g;
    *d_stride_out  = groups * d_g;
}


void xellm_repack_exp_one(const qexps *qe, int e_id) {
    const uint8_t *src = (const uint8_t *)qe->w + (size_t)e_id * qe->expert_bytes;
    uint8_t *qs_dst = qe->rp_qs + (size_t)e_id * qe->rp_qs_stride;
    uint16_t *d_dst = qe->rp_d  + (size_t)e_id * qe->rp_d_stride;
    int nb = qe->in / QK;
    if (qe->type == GT_Q8_0)
        repack_q8_0((const block_q8_0 *)src, nb, qe->out, qs_dst, d_dst);
    else if (qe->type == GT_NVFP4)
        repack_nvfp4((const block_nvfp4 *)src, nb / 2, qe->out, qs_dst, d_dst);
    else
        repack_q4_0((const block_q4_0 *)src, nb, qe->out, qs_dst, d_dst);
}

void xellm_repack_exp_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    repack_expert_ctx *rc = c;
    const int chunk = 8;
    for (;;) {
        int t0 = atomic_fetch_add_explicit(&rc->next_task, chunk, memory_order_relaxed);
        if (t0 >= rc->total_exps) break;
        int t1 = t0 + chunk;
        if (t1 > rc->total_exps) t1 = rc->total_exps;
        int ei = 0, off = 0;
        while (ei < rc->n_ent && off + rc->ent[ei].qe->n_exp <= t0) {
            off += rc->ent[ei].qe->n_exp;
            ei++;
        }
        for (int t = t0; t < t1; t++) {
            while (ei < rc->n_ent && t >= off + rc->ent[ei].qe->n_exp) {
                off += rc->ent[ei].qe->n_exp;
                ei++;
            }
            if (ei >= rc->n_ent) break;
            xellm_repack_exp_one(rc->ent[ei].qe, t - off);
        }
        if (rc->cb) {
            size_t done = atomic_fetch_add_explicit(&rc->done_exps, (size_t)(t1 - t0), memory_order_relaxed) + (size_t)(t1 - t0);
            if (tid == 0) rc->cb(rc->cb_user, "repack_exps", done, (size_t)rc->total_exps);
        }
    }
}


void xellm_hadamard(float *x, int n, int block, const int8_t *sign, int inverse) {
    float scale = 1.0f / sqrtf((float)block);
#if defined(__AVX2__)
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    if (block >= 8) {
        for (int b = 0; b < n; b += block) {
            float *xb = x + b;
            const int8_t *sb = sign ? sign + b : NULL;
            for (int j = 0; j < block; j += 8) {
                __m256 v = _mm256_loadu_ps(xb + j);
                if (!inverse && sb) {
                    __m128i s8 = _mm_loadl_epi64((const __m128i *)(sb + j));
                    v = _mm256_mul_ps(v, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)));
                }
                v = _mm256_add_ps(_mm256_xor_ps(v, s1), _mm256_permute_ps(v, 0xB1));
                v = _mm256_add_ps(_mm256_xor_ps(v, s2), _mm256_permute_ps(v, 0x4E));
                v = _mm256_add_ps(_mm256_xor_ps(v, s4), _mm256_permute2f128_ps(v, v, 0x01));
                if (block == 8) {
                    v = _mm256_mul_ps(v, vscale);
                    if (inverse && sb) {
                        __m128i s8 = _mm_loadl_epi64((const __m128i *)(sb + j));
                        v = _mm256_mul_ps(v, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)));
                    }
                }
                _mm256_storeu_ps(xb + j, v);
            }
            for (int span = 8; span < block; span *= 2) {
                const int is_last = (span * 2 == block);
                for (int k = 0; k < block; k += 2 * span) {
                    for (int j = 0; j < span; j += 8) {
                        __m256 va = _mm256_loadu_ps(xb + k + j);
                        __m256 vb = _mm256_loadu_ps(xb + k + j + span);
                        __m256 r0 = _mm256_add_ps(va, vb);
                        __m256 r1 = _mm256_sub_ps(va, vb);
                        if (is_last) {
                            r0 = _mm256_mul_ps(r0, vscale);
                            r1 = _mm256_mul_ps(r1, vscale);
                            if (inverse && sb) {
                                __m128i s8_0 = _mm_loadl_epi64((const __m128i *)(sb + k + j));
                                __m128i s8_1 = _mm_loadl_epi64((const __m128i *)(sb + k + j + span));
                                r0 = _mm256_mul_ps(r0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8_0)));
                                r1 = _mm256_mul_ps(r1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8_1)));
                            }
                        }
                        _mm256_storeu_ps(xb + k + j,        r0);
                        _mm256_storeu_ps(xb + k + j + span, r1);
                    }
                }
            }
        }
        return;
    }
#endif
    if (!inverse && sign) {
        for (int i = 0; i < n; i++) x[i] *= sign[i];
    }
    for (int b = 0; b < n; b += block) {
        float *xb = x + b;
        for (int span = 1; span < block; span *= 2) {
            for (int k = 0; k < block; k += 2 * span)
                for (int j = 0; j < span; j++) {
                    float a = xb[k + j], v = xb[k + j + span];
                    xb[k + j] = a + v; xb[k + j + span] = a - v;
                }
        }
        for (int j = 0; j < block; j++) xb[j] *= scale;
    }
    if (inverse && sign) {
        for (int i = 0; i < n; i++) x[i] *= sign[i];
    }
}


void xellm_mtp_close(xellm_mtp *mtp) {
    if (!mtp) return;
    if (mtp->repack_slab) xellm_gpu_free_host(mtp->repack_slab, mtp->repack_is_gpu);
    if (mtp->owns_gguf) gguf_close(&mtp->gguf);
    memset(mtp, 0, sizeof *mtp);
}

static qmat mk_named(const gguf_file *g, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    qmat m = { t ? t->data : NULL, NULL, NULL, NULL, t ? (int)t->ne[0] : 0, t ? (int)t->ne[1] : 0, t ? t->type : GT_Q4_0, NULL, 0 };
    return m;
}

static const float *vec_named(const gguf_file *g, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    return (t && t->type == GT_F32) ? (const float *)t->data : NULL;
}

static int mtp_repack_mats(xellm_mtp *mtp, const gguf_file *g, const void *keep_emb, qmat **mats, int n_mats) {
    size_t s_qs = 0, s_d = 0, dummy_f16 = 0;
    for (int i = 0; i < n_mats; i++) xellm_qmat_accum_bytes(mats[i], &s_qs, &s_d, &dummy_f16);
    size_t qs_b = ((s_qs ? s_qs : 64) + 4095) & ~(size_t)4095;
    size_t d_b  = ((s_d ? s_d * sizeof(uint16_t) : 64) + 4095) & ~(size_t)4095;
    size_t raw_b = qs_b + d_b;
    size_t align = raw_b >= (1u << 21) ? (1u << 21) : 64;
    size_t alloc_b = align == (1u << 21) ? ((raw_b + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : raw_b;
    int is_gpu = 0;
    void *slab = xellm_gpu_alloc_host(alloc_b, align, &is_gpu);
    if (!slab) return 1;
    mtp->repack_slab = slab;
    mtp->repack_bytes = alloc_b;
    mtp->repack_is_gpu = is_gpu;

    repack_entry *ent = malloc(sizeof(repack_entry) * (size_t)(n_mats + 1));
    if (!ent) return 1;
    int n_ent = 0, tot_grp = 0;
    uint8_t *qs_cur = (uint8_t *)slab;
    uint16_t *d_cur = (uint16_t *)((uint8_t *)slab + qs_b);
    for (int i = 0; i < n_mats; i++) xellm_qmat_plan_repack(mats[i], &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);

    int rth = tot_grp >= 8192 ? pool_default_threads() : 1;
    pool *rp = pool_create(rth, 0);
    if (rp) {
        repack_ctx rc = { ent, n_ent, tot_grp, rp, 0, 0, NULL, NULL };
        pool_run(rp, xellm_repack_job, &rc);
        pool_destroy(rp);
    } else {
        for (int i = 0; i < n_ent; i++)
            xellm_repack_qmat_slice(ent[i].qm, 0, ent[i].qm->out, ent[i].qs, ent[i].d, ent[i].fp16_b);
    }
    for (int i = 0; i < n_ent; i++) xellm_evict_repacked_qmat(g, ent[i].qm, keep_emb);
    free(ent);
    return 0;
}

int xellm_model_load_mtp(xellm_model *m, const char *mtp_path, char *err, size_t cap) {
    if (!m) ERR("null model");
    if (m->mtp.kind != XELLM_MTP_NONE) return 0;

    if (m->cfg.arch == ARCH_QWEN35 && (!mtp_path || !*mtp_path)) {
        if (m->cfg.nextn_layer < 0) ERR("qwen35 model has no embedded NextN MTP block");
        const int nl = m->cfg.nextn_layer;
        const gguf_file *g = &m->gguf;
        xellm_mtp *mtp = &m->mtp;
        mtp->kind = XELLM_MTP_QWEN35_NEXTN;
        mtp->n_layers = 1;
        uint32_t u = 1;
        gguf_get_u32(g, "qwen35.nextn_predict_layers", &u);
        mtp->predict_layers = u > 0 ? (int)u : 1;
        mtp->n_embd = m->cfg.n_embd;
        mtp->n_embd_out = m->cfg.n_embd;
        mtp->n_ff = m->cfg.n_ff;
        mtp->n_head = m->cfg.n_head;
        mtp->kv_head[0] = m->cfg.n_kv_head;
        mtp->head_dim[0] = m->cfg.head_dim;
        mtp->window[0] = 0;
        mtp->rope_dim[0] = m->cfg.rope_dim > 0 ? m->cfg.rope_dim : m->cfg.head_dim;
        mtp->rope_base[0] = m->cfg.rope_base;
        mtp->eps = m->cfg.eps;
        mtp->embd_scale = 1.0f;
        mtp->attn_scale[0] = 1.0f / sqrtf((float)mtp->head_dim[0]);
        mtp->q_gate[0] = 1;
        mtp->ffn_act = XELLM_ACT_SILU;

        mtp->enorm = vec(g, nl, "nextn.enorm.weight");
        mtp->hnorm = vec(g, nl, "nextn.hnorm.weight");
        mtp->shared_head_norm = vec(g, nl, "nextn.shared_head_norm.weight");
        if (!mtp->shared_head_norm) mtp->shared_head_norm = m->out_norm;
        mtp->eh_proj = mk(g, nl, "nextn.eh_proj.weight");
        xellm_layer *y = &mtp->layer[0];
        y->attn_norm = vec(g, nl, "attn_norm.weight");
        y->post_attn_norm = vec(g, nl, "post_attention_norm.weight");
        y->q_norm = vec(g, nl, "attn_q_norm.weight");
        y->k_norm = vec(g, nl, "attn_k_norm.weight");
        y->q = mk(g, nl, "attn_q.weight");
        y->k = mk(g, nl, "attn_k.weight");
        y->v = mk(g, nl, "attn_v.weight");
        y->o = mk(g, nl, "attn_output.weight");
        y->ffn_gate = mk(g, nl, "ffn_gate.weight");
        y->ffn_up   = mk(g, nl, "ffn_up.weight");
        y->ffn_down = mk(g, nl, "ffn_down.weight");
        if (!mtp->enorm || !mtp->hnorm || !mtp->eh_proj.w || !y->attn_norm || !y->q.w || !y->k.w || !y->v.w || !y->o.w || !y->ffn_gate.w || !y->ffn_up.w || !y->ffn_down.w) {
            xellm_mtp_close(mtp);
            ERR("qwen35 NextN block missing required tensors");
        }
        qmat *mats[] = { &mtp->eh_proj, &y->q, &y->k, &y->v, &y->o, &y->ffn_gate, &y->ffn_up, &y->ffn_down };
        if (mtp_repack_mats(mtp, &m->gguf, m->embd, mats, 8) != 0) {
            xellm_mtp_close(mtp);
            ERR("out of memory repacking Qwen3.5 NextN weights");
        }
        mtp->output_qm = m->output_qm;
        return 0;
    }

    if (m->cfg.arch == ARCH_QWEN4EXP && (!mtp_path || !*mtp_path)) {
        if (m->cfg.nextn_layer < 0) ERR("qwen4exp model has no embedded NextN MTP block");
        const int nl = m->cfg.nextn_layer;
        const gguf_file *g = &m->gguf;
        xellm_mtp *mtp = &m->mtp;
        mtp->kind = XELLM_MTP_QWEN4EXP_NEXTN;
        mtp->n_layers = 1;
        uint32_t u = 1;
        gguf_get_u32(g, "qwen4exp.nextn_predict_layers", &u);
        mtp->predict_layers = u > 0 ? (int)u : 1;
        mtp->n_embd = m->cfg.n_embd;
        mtp->n_embd_out = m->cfg.hc_count * m->cfg.n_embd;
        mtp->n_ff = m->cfg.n_ff_exp;
        mtp->n_head = m->cfg.n_head;
        int full_l = -1;
        for (int l = m->cfg.n_layer - 1; l >= 0; l--) {
            if (m->cfg.kind[l] == L_ATTN && m->cfg.window[l] == 0) { full_l = l; break; }
        }
        mtp->kv_head[0] = full_l >= 0 ? xellm_layer_kv_head(&m->cfg, full_l) : m->cfg.n_kv_head;
        mtp->head_dim[0] = full_l >= 0 ? xellm_layer_head_dim(&m->cfg, full_l) : m->cfg.head_dim;
        mtp->window[0] = 0;
        mtp->rope_dim[0] = m->cfg.rope_dim > 0 ? m->cfg.rope_dim : mtp->head_dim[0];
        mtp->rope_base[0] = m->cfg.rope_base;
        mtp->eps = m->cfg.eps;
        mtp->embd_scale = 1.0f;
        mtp->attn_scale[0] = m->cfg.attn_scale > 0.0f ? m->cfg.attn_scale : (1.0f / sqrtf((float)mtp->head_dim[0]));
        mtp->q_gate[0] = full_l >= 0 ? m->cfg.q_gate[full_l] : 1;
        mtp->ffn_act = XELLM_ACT_SILU;

        mtp->enorm = vec(g, nl, "nextn.enorm.weight");
        mtp->hnorm = vec(g, nl, "nextn.hnorm.weight");
        mtp->eh_proj = mk(g, nl, "nextn.eh_proj.weight");
        mtp->hc_head_norm = vec(g, nl, "nextn.hc_head_norm.weight");
        mtp->hc_head_down = mk(g, nl, "nextn.hc_head_down.weight");
        mtp->hc_head_up   = mk(g, nl, "nextn.hc_head_up.weight");

        xellm_layer *y = &mtp->layer[0];
        y->hc_attn_norm        = vec(g, nl, "hc_attn_norm.weight");
        y->hc_attn_down_inject = mk(g, nl, "hc_attn_down_inject.weight");
        y->hc_attn_down        = mk(g, nl, "hc_attn_down.weight");
        y->hc_attn_inject      = mk(g, nl, "hc_attn_inject.weight");
        y->hc_attn_up          = mk(g, nl, "hc_attn_up.weight");
        y->q_norm = vec(g, nl, "attn_q_norm.weight");
        y->k_norm = vec(g, nl, "attn_k_norm.weight");
        y->q = mk(g, nl, "attn_q.weight");
        y->k = mk(g, nl, "attn_k.weight");
        y->v = mk(g, nl, "attn_v.weight");
        y->o = mk(g, nl, "attn_output.weight");
        y->index_q_norm = vec(g, nl, "indexer.q_norm.weight");
        y->index_k_norm = vec(g, nl, "indexer.k_norm.weight");
        y->index_q_proj = mk(g, nl, "indexer.q_proj.weight");
        y->index_k_proj = mk(g, nl, "indexer.k_proj.weight");
        y->hc_ffn_norm        = vec(g, nl, "hc_ffn_norm.weight");
        y->hc_ffn_down_inject = mk(g, nl, "hc_ffn_down_inject.weight");
        y->hc_ffn_down        = mk(g, nl, "hc_ffn_down.weight");
        y->hc_ffn_inject      = mk(g, nl, "hc_ffn_inject.weight");
        y->hc_ffn_up          = mk(g, nl, "hc_ffn_up.weight");
        y->ffn_gate_inp = vec(g, nl, "ffn_gate_inp.weight");
        y->ffn_gate_exps = mk_exps(g, nl, "ffn_gate_exps.weight");
        y->ffn_up_exps   = mk_exps(g, nl, "ffn_up_exps.weight");
        y->ffn_down_exps = mk_exps(g, nl, "ffn_down_exps.weight");
        y->ffn_gate_inp_shexp = vec(g, nl, "ffn_gate_inp_shexp.weight");
        y->ffn_gate_shexp = mk(g, nl, "ffn_gate_shexp.weight");
        y->ffn_up_shexp   = mk(g, nl, "ffn_up_shexp.weight");
        y->ffn_down_shexp = mk(g, nl, "ffn_down_shexp.weight");

        const int has_hc_attn = y->hc_attn_up.w && (y->hc_attn_down_inject.w || (y->hc_attn_down.w && y->hc_attn_inject.w));
        const int has_hc_ffn  = y->hc_ffn_up.w && (y->hc_ffn_down_inject.w || (y->hc_ffn_down.w && y->hc_ffn_inject.w));
        if (!mtp->enorm || !mtp->hnorm || !mtp->eh_proj.w ||
            !mtp->hc_head_norm || !mtp->hc_head_down.w || !mtp->hc_head_up.w ||
            !y->hc_attn_norm || !has_hc_attn || !y->q.w || !y->k.w || !y->v.w || !y->o.w ||
            !y->hc_ffn_norm || !has_hc_ffn || !y->ffn_gate_inp ||
            !y->ffn_gate_exps.w || !y->ffn_up_exps.w || !y->ffn_down_exps.w ||
            !y->ffn_gate_inp_shexp || !y->ffn_gate_shexp.w || !y->ffn_up_shexp.w || !y->ffn_down_shexp.w) {
            xellm_mtp_close(mtp);
            ERR("qwen4exp NextN block missing required tensors");
        }
        qmat *mats[] = {
            &mtp->eh_proj, &mtp->hc_head_down, &mtp->hc_head_up,
            &y->hc_attn_down_inject, &y->hc_attn_down, &y->hc_attn_inject, &y->hc_attn_up,
            &y->q, &y->k, &y->v, &y->o, &y->index_q_proj, &y->index_k_proj,
            &y->hc_ffn_down_inject, &y->hc_ffn_down, &y->hc_ffn_inject, &y->hc_ffn_up,
            &y->ffn_gate_shexp, &y->ffn_up_shexp, &y->ffn_down_shexp
        };
        if (mtp_repack_mats(mtp, &m->gguf, m->embd, mats, (int)(sizeof(mats) / sizeof(mats[0]))) != 0) {
            xellm_mtp_close(mtp);
            ERR("out of memory repacking Qwen4exp NextN weights");
        }
        mtp->output_qm = m->output_qm;
        return 0;
    }

    if (!mtp_path || !*mtp_path) ERR("no companion MTP file specified");
    xellm_mtp *mtp = &m->mtp;
    if (gguf_open(&mtp->gguf, mtp_path, err, cap)) { xellm_mtp_close(mtp); return 1; }
    mtp->owns_gguf = 1;
    const gguf_file *g = &mtp->gguf;
    char arch[64] = "";
    if (!gguf_get_str(g, "general.architecture", arch, sizeof arch) || strcmp(arch, "gemma4-assistant") != 0) {
        xellm_mtp_close(mtp);
        ERR("unsupported MTP GGUF architecture '%s' (expected gemma4-assistant)", arch[0] ? arch : "unknown");
    }
    if (m->cfg.arch != ARCH_GEMMA4 || m->cfg.n_layer < 2) {
        xellm_mtp_close(mtp);
        ERR("gemma4-assistant requires a Gemma-4 trunk model");
    }
    uint32_t u = 0; float f = 0.0f;
    gguf_get_u32(g, "gemma4-assistant.block_count", &u); mtp->n_layers = (int)u;
    if (mtp->n_layers < 1 || mtp->n_layers > XELLM_MTP_MAX_LAYERS) { xellm_mtp_close(mtp); ERR("invalid gemma4-assistant block_count %d", mtp->n_layers); }
    u = (uint32_t)mtp->n_layers;
    gguf_get_u32(g, "gemma4-assistant.nextn_predict_layers", &u); mtp->predict_layers = u > 0 ? (int)u : mtp->n_layers;
    u = 0; gguf_get_u32(g, "gemma4-assistant.embedding_length", &u); mtp->n_embd = (int)u;
    u = 0; gguf_get_u32(g, "gemma4-assistant.embedding_length_out", &u); mtp->n_embd_out = (int)u;
    u = 0; gguf_get_u32(g, "gemma4-assistant.feed_forward_length", &u); mtp->n_ff = (int)u;
    u = 0; gguf_get_u32(g, "gemma4-assistant.attention.head_count", &u); mtp->n_head = (int)u;
    if (mtp->n_embd_out != m->cfg.n_embd || mtp->n_embd < 64 || mtp->n_ff < 64 || mtp->n_head < 1) {
        xellm_mtp_close(mtp);
        ERR("gemma4-assistant dimension mismatch with trunk (out=%d vs %d)", mtp->n_embd_out, m->cfg.n_embd);
    }

    int hd_glob = 512, hd_swa = 256, rd_glob = 512, rd_swa = 256, win_swa = 1024;
    if (gguf_get_u32(g, "gemma4-assistant.attention.key_length", &u) && u > 0) hd_glob = (int)u;
    if (gguf_get_u32(g, "gemma4-assistant.attention.key_length_swa", &u) && u > 0) hd_swa = (int)u;
    if (gguf_get_u32(g, "gemma4-assistant.rope.dimension_count", &u) && u > 0) rd_glob = (int)u;
    if (gguf_get_u32(g, "gemma4-assistant.rope.dimension_count_swa", &u) && u > 0) rd_swa = (int)u;
    if (gguf_get_u32(g, "gemma4-assistant.attention.sliding_window", &u) && u > 0) win_swa = (int)u;
    float base_glob = 1e6f, base_swa = 1e4f;
    if (gguf_get_f32(g, "gemma4-assistant.rope.freq_base", &f) && f > 1.0f) base_glob = f;
    if (gguf_get_f32(g, "gemma4-assistant.rope.freq_base_swa", &f) && f > 1.0f) base_swa = f;
    mtp->eps = 1e-6f;
    if (gguf_get_f32(g, "gemma4-assistant.attention.layer_norm_rms_epsilon", &f) && f > 0.0f) mtp->eps = f;
    mtp->embd_scale = sqrtf((float)mtp->n_embd_out);
    mtp->ffn_act = XELLM_ACT_GELU_TANH;
    mtp->kind = XELLM_MTP_GEMMA4_AST;

    int32_t kv_arr[XELLM_MTP_MAX_LAYERS] = {0};
    gguf_get_i32_arr(g, "gemma4-assistant.attention.head_count_kv", kv_arr, mtp->n_layers);
    const gguf_kv *pat = gguf_find_kv(g, "gemma4-assistant.attention.sliding_window_pattern");
    int32_t pat_arr[XELLM_MTP_MAX_LAYERS] = {0};
    int has_pat = 0;
    if (pat && pat->type == GV_ARR && pat->arr_n == (uint64_t)mtp->n_layers) {
        if (pat->arr_type == GV_BOOL || pat->arr_type == GV_U8 || pat->arr_type == GV_I8) {
            for (int l = 0; l < mtp->n_layers; l++) pat_arr[l] = pat->val[l] ? 1 : 0;
            has_pat = 1;
        } else if (gguf_get_i32_arr(g, "gemma4-assistant.attention.sliding_window_pattern", pat_arr, mtp->n_layers) == mtp->n_layers) {
            has_pat = 1;
        }
    }

    mtp->pre_proj = mk_named(g, "nextn.pre_projection.weight");
    if (!mtp->pre_proj.w) mtp->pre_proj = mk_named(g, "blk.0.nextn.pre_projection.weight");
    mtp->post_proj = mk_named(g, "nextn.post_projection.weight");
    mtp->out_norm = vec_named(g, "output_norm.weight");
    mtp->rope_freqs = vec_named(g, "rope_freqs.weight");
    const gguf_tensor *emb_t = gguf_find_tensor(g, "token_embd.weight");
    const gguf_tensor *out_t = gguf_find_tensor(g, "output.weight");
    mtp->output_w = out_t ? out_t->data : (emb_t ? emb_t->data : NULL);
    mtp->output_type = out_t ? out_t->type : (emb_t ? emb_t->type : GT_Q4_0);
    if (!mtp->pre_proj.w || !mtp->post_proj.w || !mtp->out_norm || !mtp->output_w) {
        xellm_mtp_close(mtp);
        ERR("gemma4-assistant missing required projection/output tensors");
    }

    qmat *mats[XELLM_MTP_MAX_LAYERS * 6 + 4];
    int n_mats = 0;
    mats[n_mats++] = &mtp->pre_proj;
    mats[n_mats++] = &mtp->post_proj;
    if (mtp->output_type == GT_Q4_0 || mtp->output_type == GT_Q4_1 ||
        mtp->output_type == GT_Q5_K || mtp->output_type == GT_Q8_0) {
        mtp->output_qm = (qmat){ mtp->output_w, NULL, NULL, NULL, mtp->n_embd, m->cfg.n_vocab, mtp->output_type, NULL, 0 };
        mats[n_mats++] = &mtp->output_qm;
    }
    for (int l = 0; l < mtp->n_layers; l++) {
        int is_swa = has_pat ? pat_arr[l] : (l < mtp->n_layers - 1);
        mtp->window[l] = is_swa ? win_swa : 0;
        mtp->kv_head[l] = kv_arr[l] > 0 ? kv_arr[l] : (is_swa ? 8 : 1);
        mtp->head_dim[l] = is_swa ? hd_swa : hd_glob;
        mtp->rope_dim[l] = is_swa ? rd_swa : rd_glob;
        mtp->rope_base[l] = is_swa ? base_swa : base_glob;
        mtp->attn_scale[l] = 1.0f;

        xellm_layer *y = &mtp->layer[l];
        y->attn_norm = vec(g, l, "attn_norm.weight");
        y->q_norm    = vec(g, l, "attn_q_norm.weight");
        y->post_attn_norm = vec(g, l, "post_attention_norm.weight");
        y->ffn_norm  = vec(g, l, "ffn_norm.weight");
        y->post_ffn_norm = vec(g, l, "post_ffw_norm.weight");
        y->out_scale = vec(g, l, "layer_output_scale.weight");
        y->q = mk(g, l, "attn_q.weight");
        y->o = mk(g, l, "attn_output.weight");
        y->ffn_gate = mk(g, l, "ffn_gate.weight");
        y->ffn_up   = mk(g, l, "ffn_up.weight");
        y->ffn_down = mk(g, l, "ffn_down.weight");
        if (!y->attn_norm || !y->q_norm || !y->q.w || !y->o.w || !y->ffn_gate.w || !y->ffn_up.w || !y->ffn_down.w) {
            xellm_mtp_close(mtp);
            ERR("gemma4-assistant layer %d missing required tensors", l);
        }
        mats[n_mats++] = &y->q;
        mats[n_mats++] = &y->o;
        mats[n_mats++] = &y->ffn_gate;
        mats[n_mats++] = &y->ffn_up;
        mats[n_mats++] = &y->ffn_down;
    }
    if (mtp_repack_mats(mtp, &mtp->gguf, emb_t ? emb_t->data : NULL, mats, n_mats) != 0) {
        xellm_mtp_close(mtp);
        ERR("out of memory repacking gemma4-assistant weights");
    }
    return 0;
}

