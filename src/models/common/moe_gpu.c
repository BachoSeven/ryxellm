#include "moe_gpu.h"
#include "ops_simd.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

int xellm_moe_gpu_ensure_stage(xellm_engine *e) {
    if (!e->moe_stage) {
        e->moe_stage = xellm_gpu_alloc_host(XELLM_MOE_STAGE_BYTES, 4096, &e->moe_stage_is_gpu);
        if (e->moe_stage) e->moe_stage_bytes = XELLM_MOE_STAGE_BYTES;
    }
    return (e->moe_stage && e->moe_stage_is_gpu) ? 0 : -1;
}

void xellm_moe_exp_rp_sizes(int type, int in_dim, int out_dim, size_t *qs_b, size_t *d_b) {
    const size_t ng = (size_t)((out_dim + 7) / 8);
    const size_t nb = (size_t)(in_dim / QK);
    switch (type) {
    case GT_Q8_0:   *qs_b = ng * nb * 256u; *d_b = ng * nb * 8u * sizeof(uint16_t);  break;
    case GT_Q4_1:
    case GT_Q4_K:   *qs_b = ng * nb * 128u; *d_b = ng * nb * 16u * sizeof(uint16_t); break;
    case GT_Q5_K:   *qs_b = ng * nb * 160u; *d_b = ng * nb * 10u * sizeof(uint16_t); break;
    default:        *qs_b = ng * nb * 128u; *d_b = ng * nb * 8u * sizeof(uint16_t);  break;
    }
}

void xellm_moe_repack_expert(int type, const uint8_t *src, int in_dim, int out_dim, uint8_t *qs, uint16_t *d) {
    const int nb = in_dim / QK;
    switch (type) {
    case GT_Q8_0:   repack_q8_0((const block_q8_0 *)src, nb, out_dim, qs, d);     break;
    case GT_NVFP4:  repack_nvfp4((const block_nvfp4 *)src, nb / 2, out_dim, qs, d); break;
    case GT_Q4_1:   repack_q4_1((const block_q4_1 *)src, nb, out_dim, qs, d);     break;
    case GT_Q4_K:   repack_q4_K((const block_q4_K *)src, nb, out_dim, qs, d);     break;
    case GT_Q5_K:   repack_q5_K((const block_q5_K *)src, nb, out_dim, qs, d);     break;
    case GT_IQ4_XS: repack_iq4_xs((const block_iq4_xs *)src, nb, out_dim, qs, d); break;
    case GT_IQ4_NL:
    default:        repack_q4_0((const block_q4_0 *)src, nb, out_dim, qs, d);     break;
    }
}

static int *moe_group_pairs(const int32_t *ids, int n, int K, int n_exp,
                            int32_t *exp_cnt, int32_t *exp_off, int32_t *active_exps, int *n_active_out) {
    int32_t exp_cur[512] = { 0 };
    int n_active = 0, off = 0;
    memset(exp_cnt, 0, (size_t)n_exp * sizeof(int32_t));
    for (int pk = 0; pk < n * K; pk++) exp_cnt[ids[pk]]++;
    for (int e_id = 0; e_id < n_exp; e_id++) {
        exp_off[e_id] = exp_cur[e_id] = off;
        off += exp_cnt[e_id];
        if (exp_cnt[e_id] > 0) active_exps[n_active++] = e_id;
    }
    *n_active_out = n_active;
    if (n_active == 0) return NULL;
    int *pair_list = malloc((size_t)n * K * sizeof(int));
    if (!pair_list) return NULL;
    for (int pk = 0; pk < n * K; pk++) pair_list[exp_cur[ids[pk]]++] = pk;
    return pair_list;
}

typedef struct {
    int cnt[4];
    int off[4];
    int total;
} moe_tiers;

static inline int moe_max_tile_m(int t0, int t1, int t2) {
    int m = 32;
    int ts[3] = { t0, t1, t2 };
    for (int i = 0; i < 3; i++) {
        int ti = ts[i];
        int cap = (ti == GT_Q4_1 || ti == GT_Q4_K || ti == GT_IQ4_XS || ti == GT_IQ4_NL) ? 32 : 16;
        if (cap < m) m = cap;
    }
    return m;
}

static inline int moe_tier_idx(int rem, int max_tile_m) {
    if (max_tile_m >= 64 && rem > 32) return 3;
    if (max_tile_m >= 32 && rem > 16) return 2;
    if (max_tile_m >= 16 && rem > 8)  return 1;
    return 0;
}

static void moe_build_tiles(const int32_t *active_exps, const int32_t *exp_cnt,
                            int ai, int n_batch, int max_tile_m,
                            int32_t *tiles_out, int32_t *n_tiles_out, moe_tiers *tiers_out) {
    static const int tier_m[4] = { 8, 16, 32, 64 };
    moe_tiers tr = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, 0 };
    for (int bi = 0; bi < n_batch; bi++) {
        int cnt = exp_cnt[active_exps[ai + bi]];
        for (int pos = 0; pos < cnt; ) {
            int ti = moe_tier_idx(cnt - pos, max_tile_m);
            tr.cnt[ti]++;
            pos += tier_m[ti];
        }
    }
    int cur = 0;
    for (int t = 0; t < 4; t++) {
        tr.off[t] = cur;
        cur += tr.cnt[t];
    }
    tr.total = cur;
    if (n_tiles_out) {
        for (int t = 0; t < 4; t++) n_tiles_out[t] = tr.cnt[t];
    }
    int tier_cur[4] = { tr.off[0], tr.off[1], tr.off[2], tr.off[3] };
    int pair_off = 0;
    for (int bi = 0; bi < n_batch; bi++) {
        int cnt = exp_cnt[active_exps[ai + bi]];
        for (int pos = 0; pos < cnt; ) {
            int ti = moe_tier_idx(cnt - pos, max_tile_m);
            int32_t *td = tiles_out + (size_t)(tier_cur[ti]++) * 4;
            td[0] = bi;
            td[1] = pair_off;
            td[2] = cnt;
            td[3] = pos;
            pos += tier_m[ti];
        }
        pair_off += cnt;
    }
    if (tiers_out) *tiers_out = tr;
}

typedef struct {
    const xellm_moe_gpu_cfg *cfg;
    const int32_t *active_exps;
    int ai_start, n_batch, n_embd, n_ff_exp;
    uint8_t *w_base;
    size_t g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b, exp_stride;
    qmat *qm_g, *qm_u, *qm_d;
    pool *pool;
} moe_stage_job;

static void moe_stage_worker(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    moe_stage_job *j = c;
    const xellm_moe_gpu_cfg *cfg = j->cfg;
    int lo, hi;
    while (pool_next(j->pool, j->n_batch, 1, &lo, &hi)) {
        for (int bi = lo; bi < hi; bi++) {
            int exp_id = j->active_exps[j->ai_start + bi];
            uint8_t *eb = j->w_base + (size_t)bi * j->exp_stride;
            if (cfg->fused_gu) {
                uint8_t  *gu_qs = eb;
                uint16_t *gu_d  = (uint16_t *)(gu_qs + j->g_qs_b);
                uint8_t  *dn_qs = (uint8_t *)gu_d + j->g_d_b;
                uint16_t *dn_d  = (uint16_t *)(dn_qs + j->d_qs_b);
                const uint8_t *gu_src = (const uint8_t *)cfg->gate_up->w + (size_t)exp_id * cfg->gate_up->expert_bytes;
                const uint8_t *dn_src = (const uint8_t *)cfg->down_exp->w + (size_t)exp_id * cfg->down_exp->expert_bytes;
                xellm_moe_repack_expert(cfg->gate_up->type, gu_src, j->n_embd, 2 * j->n_ff_exp, gu_qs, gu_d);
                xellm_moe_repack_expert(cfg->down_exp->type, dn_src, j->n_ff_exp, j->n_embd, dn_qs, dn_d);
                j->qm_g[bi] = (qmat){ NULL, gu_qs, gu_d, NULL, j->n_embd, 2 * j->n_ff_exp, cfg->gate_up->type, NULL, 0 };
                j->qm_d[bi] = (qmat){ NULL, dn_qs, dn_d, NULL, j->n_ff_exp, j->n_embd, cfg->down_exp->type, NULL, 0 };
            } else {
                uint8_t  *g_qs = eb;
                uint16_t *g_d  = (uint16_t *)(g_qs + j->g_qs_b);
                uint8_t  *u_qs = (uint8_t *)g_d + j->g_d_b;
                uint16_t *u_d  = (uint16_t *)(u_qs + j->u_qs_b);
                uint8_t  *d_qs = (uint8_t *)u_d + j->u_d_b;
                uint16_t *d_d  = (uint16_t *)(d_qs + j->d_qs_b);
                const uint8_t *g_src = (const uint8_t *)cfg->gate_exp->w + (size_t)exp_id * cfg->gate_exp->expert_bytes;
                const uint8_t *u_src = (const uint8_t *)cfg->up_exp->w + (size_t)exp_id * cfg->up_exp->expert_bytes;
                const uint8_t *d_src = (const uint8_t *)cfg->down_exp->w + (size_t)exp_id * cfg->down_exp->expert_bytes;
                xellm_moe_repack_expert(cfg->gate_exp->type, g_src, j->n_embd, j->n_ff_exp, g_qs, g_d);
                xellm_moe_repack_expert(cfg->up_exp->type, u_src, j->n_embd, j->n_ff_exp, u_qs, u_d);
                xellm_moe_repack_expert(cfg->down_exp->type, d_src, j->n_ff_exp, j->n_embd, d_qs, d_d);
                j->qm_g[bi] = (qmat){ NULL, g_qs, g_d, NULL, j->n_embd, j->n_ff_exp, cfg->gate_exp->type, NULL, 0 };
                j->qm_u[bi] = (qmat){ NULL, u_qs, u_d, NULL, j->n_embd, j->n_ff_exp, cfg->up_exp->type, NULL, 0 };
                j->qm_d[bi] = (qmat){ NULL, d_qs, d_d, NULL, j->n_ff_exp, j->n_embd, cfg->down_exp->type, NULL, 0 };
            }
        }
    }
}

static void moe_prepare_batch(xellm_engine *e, const xellm_moe_gpu_cfg *cfg,
                              const int32_t *active_exps, const int32_t *exp_cnt,
                              const int32_t *exp_off, const int *pair_list,
                              int n, int K, int E, int FF,
                              int ai, int n_batch, int use_pre_rp, int max_tile_m,
                              size_t g_qs_b, size_t g_d_b, size_t u_qs_b, size_t u_d_b,
                              size_t d_qs_b, size_t d_d_b, size_t exp_stride,
                              uint8_t *w_base, qmat *qm_g, qmat *qm_u, qmat *qm_d,
                              int32_t *tok_batch_slot, int32_t *pair_src_tok, float *pair_scales,
                              int32_t *tiles_out, int32_t *n_tiles_out, moe_tiers *tiers_out) {
    const int pr = e->prof_on;
    double t0 = pr ? xellm_prof_now() : 0.0;
    if (use_pre_rp && cfg->fused_gu) {
        const qexps *gu = cfg->gate_up, *dn = cfg->down_exp;
        for (int bi = 0; bi < n_batch; bi++) {
            int exp_id = active_exps[ai + bi];
            qm_g[bi] = (qmat){ NULL, gu->rp_qs + (size_t)exp_id * gu->rp_qs_stride,
                                     gu->rp_d  + (size_t)exp_id * gu->rp_d_stride,
                                     NULL, E, 2 * FF, gu->type, NULL, 0 };
            qm_d[bi] = (qmat){ NULL, dn->rp_qs + (size_t)exp_id * dn->rp_qs_stride,
                                     dn->rp_d  + (size_t)exp_id * dn->rp_d_stride,
                                     NULL, FF, E, dn->type, NULL, 0 };
        }
    } else {
        moe_stage_job sj = {
            cfg, active_exps, ai, n_batch, E, FF, w_base,
            g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b, exp_stride,
            qm_g, qm_u, qm_d, e->pool
        };
        static int spin_init = 0, moe_spin = 1;
        if (!spin_init) {
            const char *es = getenv("XELLM_MOE_SPIN");
            moe_spin = es ? atoi(es) : 1;
            spin_init = 1;
        }
        if (moe_spin) pool_set_spin(e->pool, 1);
        pool_run(e->pool, moe_stage_worker, &sj);
        if (moe_spin) pool_set_spin(e->pool, 0);
    }
    double t1 = pr ? xellm_prof_now() : 0.0;

    memset(tok_batch_slot, -1, (size_t)n * K * sizeof(int32_t));
    int pair_off = 0;
    for (int bi = 0; bi < n_batch; bi++) {
        int exp_id = active_exps[ai + bi];
        int eoff = exp_off[exp_id], cnt = exp_cnt[exp_id];
        float g_scale = (cfg->apply_gu_scale && cfg->gate_up && cfg->gate_up->scale) ? cfg->gate_up->scale[exp_id] : 1.0f;
        for (int u = 0; u < cnt; u++) {
            int pk = pair_list[eoff + u];
            int slot_idx = pair_off + u;
            tok_batch_slot[pk] = slot_idx;
            pair_src_tok[slot_idx] = pk / K;
            if (pair_scales) pair_scales[slot_idx] = g_scale;
        }
        pair_off += cnt;
    }
    if (tiles_out) {
        moe_build_tiles(active_exps, exp_cnt, ai, n_batch, max_tile_m, tiles_out, n_tiles_out, tiers_out);
    } else if (tiers_out) {
        memset(tiers_out, 0, sizeof(*tiers_out));
    }
    double t2 = pr ? xellm_prof_now() : 0.0;
    if (pr) {
        e->ink_moe_prof.repack += t1 - t0;
        e->ink_moe_prof.act_pack += t2 - t1;
    }
}

static int moe_run_grouped_tiers(xellm_gpu *gpu, int type, const uint8_t *qs, const uint16_t *d,
                                 size_t exp_stride, float *out, const void *in_f16,
                                 const int32_t *tiles, const int32_t *n_tiles_ptr,
                                 const moe_tiers *tr, int out_dim, int in_dim) {
    static const int tier_m[4] = { 8, 16, 32, 64 };
    for (int t = 0; t < 4; t++) {
        if (tr->cnt[t] <= 0) continue;
        if (xellm_gpu_mm_q_f16_grouped_async(gpu, type, qs, d,
                                           (uint64_t)exp_stride, (uint64_t)(exp_stride / sizeof(uint16_t)),
                                           out, in_f16, tiles + (size_t)tr->off[t] * 4,
                                           &n_tiles_ptr[t], tr->cnt[t], out_dim, out_dim, in_dim, tier_m[t]) != 0)
            return -1;
    }
    return 0;
}

int xellm_moe_gpu_run(xellm_fwd_ctx *f, const float *x_in, float *out, const xellm_moe_gpu_cfg *cfg) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const int n = f->n_tok, E = c->n_embd, FF = c->n_ff_exp, n_exp = c->n_expert, K = c->n_expert_used;
    if (n_exp > 512 || xellm_moe_gpu_ensure_stage(e) != 0) return -1;

    int32_t exp_cnt[512], exp_off[512], active_exps[512];
    int n_active = 0;
    int *pair_list = moe_group_pairs(cfg->ids, n, K, n_exp, exp_cnt, exp_off, active_exps, &n_active);
    if (n_active == 0) {
        if (cfg->zero_empty) memset(out, 0, (size_t)n * E * sizeof(float));
        return 0;
    }
    if (!pair_list) return -1;

    int max_batch_pairs = n * K < cfg->max_batch_pairs_cap ? n * K : cfg->max_batch_pairs_cap;
    if (max_batch_pairs < n) max_batch_pairs = n;

    uint16_t *moe_in_f16[2] = { NULL }, *cur_f16 = NULL, *moe_h_f16 = NULL;
    float *moe_gu_out = NULL, *moe_g_out = NULL, *moe_u_out = NULL, *moe_dn_out = NULL;
    float *pair_scales[2] = { NULL }, *weights_usm = NULL;
    int32_t *tok_batch_slot[2] = { NULL }, *pair_src_tok[2] = { NULL }, *tiles[2] = { NULL }, *n_tiles_ptr[2] = { NULL };
    size_t scratch_bytes = 0;
    for (int pass = 0; pass < 3; pass++) {
        int dry = (pass < 2);
        int max_tiles_batch = max_batch_pairs / 8 + 256;
        xellm_arena ma = xellm_arena_init(dry ? NULL : e->moe_stage, dry ? 0 : e->moe_stage_bytes);
        moe_in_f16[0]     = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_batch_pairs * E, uint16_t, 64);
        moe_in_f16[1]     = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_batch_pairs * E, uint16_t, 64);
        cur_f16           = (cfg->ha_ready && e->ha_is_gpu) ? (uint16_t *)e->act_f16_buf : XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)n * E, uint16_t, 64);
        if (cfg->fused_gu) {
            moe_gu_out    = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_batch_pairs * 2 * FF, float, 64);
        } else if (!cfg->use_grouped_gu_silu) {
            moe_g_out     = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_batch_pairs * FF, float, 64);
            moe_u_out     = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_batch_pairs * FF, float, 64);
        }
        moe_h_f16         = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_batch_pairs * FF, uint16_t, 64);
        moe_dn_out        = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_batch_pairs * E, float, 64);
        if (cfg->fused_gu) {
            pair_scales[0]= XELLM_ARENA_ALLOC_ALIGN(&ma, max_batch_pairs, float, 64);
            pair_scales[1]= XELLM_ARENA_ALLOC_ALIGN(&ma, max_batch_pairs, float, 64);
        }
        weights_usm       = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)n * K, float, 64);
        tok_batch_slot[0] = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)n * K, int32_t, 4096);
        tok_batch_slot[1] = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)n * K, int32_t, 4096);
        pair_src_tok[0]   = XELLM_ARENA_ALLOC_ALIGN(&ma, max_batch_pairs, int32_t, 64);
        pair_src_tok[1]   = XELLM_ARENA_ALLOC_ALIGN(&ma, max_batch_pairs, int32_t, 64);
        if (cfg->use_grouped) {
            tiles[0]      = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_tiles_batch * 4, int32_t, 64);
            tiles[1]      = XELLM_ARENA_ALLOC_ALIGN(&ma, (size_t)max_tiles_batch * 4, int32_t, 64);
            n_tiles_ptr[0]= XELLM_ARENA_ALLOC_ALIGN(&ma, 4, int32_t, 64);
            n_tiles_ptr[1]= XELLM_ARENA_ALLOC_ALIGN(&ma, 4, int32_t, 64);
        }
        scratch_bytes = xellm_arena_align_up(xellm_arena_size(&ma), 64);
        if (pass == 0 && scratch_bytes > e->moe_stage_bytes / 2 && max_batch_pairs > 1024 && max_batch_pairs > n) {
            max_batch_pairs = n > 1024 ? n : 1024;
            continue;
        }
        if (dry) pass = 1;
        if (scratch_bytes >= e->moe_stage_bytes) { free(pair_list); return -1; }
    }

    size_t w_cap_half = ((e->moe_stage_bytes - scratch_bytes) / 2u) & ~(size_t)63u;
    uint8_t *w_base[2] = { (uint8_t *)e->moe_stage + scratch_bytes,
                           (uint8_t *)e->moe_stage + scratch_bytes + w_cap_half };

    if (cfg->apply_dn_scale && cfg->down_exp->scale) {
        for (int pk = 0; pk < n * K; pk++) weights_usm[pk] = cfg->weights[pk] * cfg->down_exp->scale[cfg->ids[pk]];
    } else {
        memcpy(weights_usm, cfg->weights, (size_t)n * K * sizeof(float));
    }

    const int pr = e->prof_on;
    double t_xnf16_0 = pr ? xellm_prof_now() : 0.0;
    if (!(cfg->ha_ready && e->ha_is_gpu)) {
        for (int i = 0; i < n * E; i++) cur_f16[i] = lf_f32_to_f16(x_in[i]);
    }
    if (pr) e->ink_moe_prof.act_pack += xellm_prof_now() - t_xnf16_0;

    size_t g_qs_b = 0, g_d_b = 0, u_qs_b = 0, u_d_b = 0, d_qs_b = 0, d_d_b = 0;
    if (cfg->fused_gu) {
        xellm_moe_exp_rp_sizes(cfg->gate_up->type, E, 2 * FF, &g_qs_b, &g_d_b);
    } else {
        xellm_moe_exp_rp_sizes(cfg->gate_exp->type, E, FF, &g_qs_b, &g_d_b);
        xellm_moe_exp_rp_sizes(cfg->up_exp->type, E, FF, &u_qs_b, &u_d_b);
    }
    xellm_moe_exp_rp_sizes(cfg->down_exp->type, FF, E, &d_qs_b, &d_d_b);
    const int use_pre_rp = cfg->allow_pre_rp && cfg->fused_gu &&
                           cfg->gate_up->rp_qs && cfg->gate_up->rp_d && cfg->down_exp->rp_qs && cfg->down_exp->rp_d && e->model->exp_rp_is_gpu;
    size_t exp_stride = (g_qs_b + g_d_b + u_qs_b + u_d_b + d_qs_b + d_d_b + 63u) & ~(size_t)63u;
    static int cap_init = 0, env_first_cap = -1, env_max_cap = -1;
    if (!cap_init) {
        const char *ef = getenv("XELLM_MOE_FIRST_CAP");
        const char *em = getenv("XELLM_MOE_MAX_CAP");
        if (ef) env_first_cap = atoi(ef);
        if (em) env_max_cap = atoi(em);
        cap_init = 1;
    }
    int max_exps_batch = use_pre_rp ? n_active : (int)(w_cap_half / exp_stride);
    int max_cap = env_max_cap >= 0 ? env_max_cap : (cfg->max_batch_exp_cap > 0 ? cfg->max_batch_exp_cap : 256);
    if (max_exps_batch > max_cap) max_exps_batch = max_cap;
    if (max_exps_batch < 1) { free(pair_list); return -1; }

    int first_cap_cfg = env_first_cap >= 0 ? env_first_cap : cfg->first_batch_exp_cap;
    int b_ai[512], b_end[512], b_pairs[512], n_batches = 0;
    for (int ai = 0; ai < n_active; ) {
        int ai_end = ai, batch_pairs = 0;
        int cap_exps = (first_cap_cfg > 0 && n_batches == 0 && n_active > 32 && max_exps_batch > first_cap_cfg)
                     ? first_cap_cfg : max_exps_batch;
        while (ai_end < n_active && (ai_end - ai) < cap_exps) {
            int cnt = exp_cnt[active_exps[ai_end]];
            if (ai_end > ai && batch_pairs + cnt > max_batch_pairs) break;
            batch_pairs += cnt;
            ai_end++;
        }
        b_ai[n_batches] = ai;
        b_end[n_batches] = ai_end;
        b_pairs[n_batches] = batch_pairs;
        n_batches++;
        ai = ai_end;
    }

    if (pr) {
        e->ink_moe_prof.calls++;
        e->ink_moe_prof.n_exps += n_active;
        e->ink_moe_prof.n_batches += n_batches;
    }

    static const int tier_m[4] = { 8, 16, 32, 64 };
    const int max_tile_m = cfg->fused_gu ? 16 : moe_max_tile_m(cfg->gate_exp->type, cfg->up_exp->type, cfg->down_exp->type);
    qmat qm_g[2][256], qm_u[2][256], qm_d[2][256];
    moe_tiers tiers_slot[2];
    moe_prepare_batch(e, cfg, active_exps, exp_cnt, exp_off, pair_list,
                      n, K, E, FF, b_ai[0], b_end[0] - b_ai[0], use_pre_rp, max_tile_m,
                      g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b, exp_stride,
                      w_base[0], qm_g[0], qm_u[0], qm_d[0],
                      tok_batch_slot[0], pair_src_tok[0], pair_scales[0],
                      cfg->use_grouped ? tiles[0] : NULL,
                      cfg->use_grouped ? n_tiles_ptr[0] : NULL,
                      &tiers_slot[0]);

    for (int b = 0; b < n_batches; b++) {
        int slot = b & 1;
        int ai = b_ai[b], n_batch = b_end[b] - ai, batch_pairs = b_pairs[b];
        double tg0 = pr ? xellm_prof_now() : 0.0;

        if (xellm_gpu_ink_moe_scatter_in_f16_h(e->gpu, cur_f16, pair_src_tok[slot],
                                             moe_in_f16[slot], E, batch_pairs) != 0) {
            free(pair_list); return -1;
        }
        if (cfg->fused_gu) {
            int pair_off = 0;
            for (int bi = 0; bi < n_batch; bi++) {
                int cnt = exp_cnt[active_exps[ai + bi]];
                mm_task t_gu = { &qm_g[slot][bi], moe_gu_out + (size_t)pair_off * 2 * FF, 2 * FF };
                if (xellm_gpu_mm_q_f16_async(e->gpu, &t_gu, 1, moe_in_f16[slot] + (size_t)pair_off * E, E, cnt) != 0) {
                    free(pair_list); return -1;
                }
                pair_off += cnt;
            }
            if (xellm_gpu_ink_situ_f16(e->gpu, moe_gu_out, moe_h_f16, pair_scales[slot], batch_pairs, FF,
                                     cfg->situ_beta, cfg->situ_linear_beta) != 0) {
                free(pair_list); return -1;
            }
            pair_off = 0;
            for (int bi = 0; bi < n_batch; bi++) {
                int cnt = exp_cnt[active_exps[ai + bi]];
                mm_task t_dn = { &qm_d[slot][bi], moe_dn_out + (size_t)pair_off * E, E };
                if (xellm_gpu_mm_q_f16_async(e->gpu, &t_dn, 1, moe_h_f16 + (size_t)pair_off * FF, FF, cnt) != 0) {
                    free(pair_list); return -1;
                }
                pair_off += cnt;
            }
        } else if (cfg->use_grouped) {
            const moe_tiers *tr = &tiers_slot[slot];
            const uint8_t *wb = w_base[slot];
            const uint8_t *g_qs = wb;
            const uint16_t *g_d = (const uint16_t *)(g_qs + g_qs_b);
            const uint8_t *u_qs = (const uint8_t *)g_d + g_d_b;
            const uint16_t *u_d = (const uint16_t *)(u_qs + u_qs_b);
            const uint8_t *d_qs = (const uint8_t *)u_d + u_d_b;
            const uint16_t *d_d = (const uint16_t *)(d_qs + d_qs_b);
            if (cfg->use_grouped_gu_silu) {
                for (int t = 0; t < 4; t++) {
                    if (tr->cnt[t] <= 0) continue;
                    if (xellm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(e->gpu, g_qs, g_d, u_qs, u_d,
                                                                    (uint64_t)exp_stride, (uint64_t)(exp_stride / sizeof(uint16_t)),
                                                                    moe_h_f16, moe_in_f16[slot],
                                                                    tiles[slot] + (size_t)tr->off[t] * 4,
                                                                    &n_tiles_ptr[slot][t], tr->cnt[t],
                                                                    FF, FF, E, tier_m[t]) != 0) {
                        free(pair_list); return -1;
                    }
                }
                if (xellm_gpu_barrier(e->gpu) != 0) { free(pair_list); return -1; }
            } else {
                if (moe_run_grouped_tiers(e->gpu, cfg->gate_exp->type, g_qs, g_d, exp_stride,
                                          moe_g_out, moe_in_f16[slot], tiles[slot], n_tiles_ptr[slot], tr, FF, E) != 0 ||
                    moe_run_grouped_tiers(e->gpu, cfg->up_exp->type, u_qs, u_d, exp_stride,
                                          moe_u_out, moe_in_f16[slot], tiles[slot], n_tiles_ptr[slot], tr, FF, E) != 0 ||
                    xellm_gpu_barrier(e->gpu) != 0 ||
                    xellm_gpu_silu_mul_f16(e->gpu, moe_g_out, FF, moe_u_out, FF, moe_h_f16, FF, batch_pairs, FF) != 0) {
                    free(pair_list); return -1;
                }
            }
            if (moe_run_grouped_tiers(e->gpu, cfg->down_exp->type, d_qs, d_d, exp_stride,
                                      moe_dn_out, moe_h_f16, tiles[slot], n_tiles_ptr[slot], tr, E, FF) != 0 ||
                xellm_gpu_barrier(e->gpu) != 0) {
                free(pair_list); return -1;
            }
        } else {
            int pair_off = 0;
            for (int bi = 0; bi < n_batch; bi++) {
                int cnt = exp_cnt[active_exps[ai + bi]];
                mm_task t_gu[2] = {
                    { &qm_g[slot][bi], moe_g_out + (size_t)pair_off * FF, FF },
                    { &qm_u[slot][bi], moe_u_out + (size_t)pair_off * FF, FF }
                };
                if (xellm_gpu_mm_q_f16_nobarrier_async(e->gpu, t_gu, 2, moe_in_f16[slot] + (size_t)pair_off * E, E, cnt) != 0) {
                    free(pair_list); return -1;
                }
                pair_off += cnt;
            }
            if (xellm_gpu_barrier(e->gpu) != 0) { free(pair_list); return -1; }
            if (xellm_gpu_silu_mul_f16(e->gpu, moe_g_out, FF, moe_u_out, FF, moe_h_f16, FF, batch_pairs, FF) != 0) {
                free(pair_list); return -1;
            }
            pair_off = 0;
            for (int bi = 0; bi < n_batch; bi++) {
                int cnt = exp_cnt[active_exps[ai + bi]];
                mm_task t_dn = { &qm_d[slot][bi], moe_dn_out + (size_t)pair_off * E, E };
                if (xellm_gpu_mm_q_f16_nobarrier_async(e->gpu, &t_dn, 1, moe_h_f16 + (size_t)pair_off * FF, FF, cnt) != 0) {
                    free(pair_list); return -1;
                }
                pair_off += cnt;
            }
            if (xellm_gpu_barrier(e->gpu) != 0) { free(pair_list); return -1; }
        }

        if (xellm_gpu_ink_moe_scatter_add(e->gpu, out, moe_dn_out, tok_batch_slot[slot],
                                        weights_usm, n, K, E, b == 0 ? 1 : 0) != 0) {
            free(pair_list); return -1;
        }
        if (b + 1 < n_batches) {
            xellm_gpu_moe_signal(e->gpu, slot);
            int next_slot = (b + 1) & 1;
            if (b >= 1 && xellm_gpu_moe_wait(e->gpu, next_slot) != 0) {
                free(pair_list); return -1;
            }
            if (pr) e->ink_moe_prof.gpu_moe += xellm_prof_now() - tg0;
            int nb_next = b_end[b + 1] - b_ai[b + 1];
            moe_prepare_batch(e, cfg, active_exps, exp_cnt, exp_off, pair_list,
                              n, K, E, FF, b_ai[b + 1], nb_next, use_pre_rp, max_tile_m,
                              g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b, exp_stride,
                              w_base[next_slot], qm_g[next_slot], qm_u[next_slot], qm_d[next_slot],
                              tok_batch_slot[next_slot], pair_src_tok[next_slot],
                              pair_scales[next_slot],
                              cfg->use_grouped ? tiles[next_slot] : NULL,
                              cfg->use_grouped ? n_tiles_ptr[next_slot] : NULL,
                              &tiers_slot[next_slot]);
        } else {
            if (xellm_gpu_sync(e->gpu) != 0) { free(pair_list); return -1; }
            if (pr) e->ink_moe_prof.gpu_moe += xellm_prof_now() - tg0;
        }
    }

    free(pair_list);
    return 0;
}
