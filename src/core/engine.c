#include "engine_int.h"
#include "model_spec.h"
#include "mtp.h"
#include "ops_simd.h"
#include "dspark.h"
#include "arena.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *xalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64)) return NULL;
    return p;
}
static int imax(int a, int b) { return a > b ? a : b; }

static void refresh_kernel_desc(xellm_engine *e) {
    if (!e) return;
    if (e->fp16) snprintf(e->kernel_desc, sizeof e->kernel_desc, "fp16");
    else if (xellm_engine_gpu_active(e)) snprintf(e->kernel_desc, sizeof e->kernel_desc, "%s+xmx%s",
                                                e->kernel, e->act_f32 ? "-f32a" : (e->act_f16 ? "-f16a" : ""));
    else snprintf(e->kernel_desc, sizeof e->kernel_desc, "%s", e->kernel);
}

static void free_scratch_buffers(float *x, int x_gpu, block_q8 *qa, int qa_gpu,
                                 void *ha, int ha_gpu, void *hb, int hb_gpu,
                                 float *b[4], int b_gpu[4], float *fa, int fa_gpu, float *hlast, int hlast_gpu, void *hq, int hq_gpu) {
    xellm_gpu_free_host(x, x_gpu);
    xellm_gpu_free_host(qa, qa_gpu);
    if (ha) xellm_gpu_free_host(ha, ha_gpu);
    if (hb) xellm_gpu_free_host(hb, hb_gpu);
    for (int i = 0; i < 4; i++) xellm_gpu_free_host(b[i], b_gpu[i]);
    xellm_gpu_free_host(fa, fa_gpu);
    xellm_gpu_free_host(hlast, hlast_gpu); xellm_gpu_free_host(hq, hq_gpu);
}


static size_t engine_scratch_per_tok(const xellm_engine *e) {
    const int E = e->model->cfg.n_embd;
    const xellm_model_spec *spec = xellm_model_spec_for(e->model);
    size_t model_pt = (spec && spec->buf_per_tok) ? spec->buf_per_tok(e) : 0;
    size_t s = sizeof(float) * (size_t)E + sizeof(block_q8) * (size_t)e->qstride +
               4 * sizeof(float) * (size_t)e->maxout + sizeof(float) * (size_t)e->maxk +
               sizeof(float) * (size_t)E + e->hq_row + model_pt;
    if (e->gpu) s += 2 * sizeof(uint16_t) * (size_t)e->maxk;
    if (e->model->had_block) s += sizeof(float) * (size_t)e->maxk;
    return s ? s : 1;
}

static int engine_max_pow2_batch(const xellm_engine *e) {
    size_t avail = xellm_mem_available_bytes();
    if (avail == 0) return 512;
    size_t per_tok = engine_scratch_per_tok(e);
    size_t held = (size_t)e->max_batch * per_tok;
    size_t budget = (avail + held) / 8;
    size_t max_tok = budget / per_tok;
    if (max_tok < 1) return 1;
    int p = 1;
    while ((size_t)p <= max_tok / 2 && p <= (1 << 14)) p <<= 1;
    if (e->gpu && e->gpu_mode > 0 && e->model) {
        const xellm_arch_profile *prof = xellm_arch_profile_for(e->model);
        if (prof->gpu_batch_cap > 0 && p > prof->gpu_batch_cap) {
            p = prof->gpu_batch_cap;
        }
    }
    return p;
}

static void *scratch_alloc(const xellm_engine *e, size_t sz, int *is_gpu) {
    *is_gpu = 0;
    return e->gpu ? xellm_gpu_alloc_host(sz, 4096, is_gpu) : xalloc(sz);
}

static int engine_alloc_scratch(xellm_engine *e, int batch) {
    const int E = e->model->cfg.n_embd;
    int nx_gpu = 0, nqa_gpu = 0, nha_gpu = 0, nhb_gpu = 0, nfa_gpu = 0, nhlast_gpu = 0, nhq_gpu = 0, nb_gpu[4] = { 0 };
    float *nx = scratch_alloc(e, sizeof(float) * (size_t)batch * E, &nx_gpu);
    block_q8 *nqa = scratch_alloc(e, sizeof(block_q8) * (size_t)batch * e->qstride, &nqa_gpu);
    void *nha = e->gpu ? xellm_gpu_alloc_host(sizeof(uint16_t) * (size_t)batch * e->maxk, 4096, &nha_gpu) : NULL;
    void *nhb = e->gpu ? xellm_gpu_alloc_host(sizeof(uint16_t) * (size_t)batch * e->maxk, 4096, &nhb_gpu) : NULL;
    float *nfa = scratch_alloc(e, sizeof(float) * (size_t)batch * e->maxk, &nfa_gpu);
    float *nb[4] = { NULL };
    for (int i = 0; i < 4; i++)
        nb[i] = scratch_alloc(e, sizeof(float) * (size_t)batch * e->maxout, &nb_gpu[i]);
    int max_h = batch > 16 ? batch : 16;
    int nhad_gpu = 0, nink_gpu = 0;
    float *nhad = e->model->had_block ? scratch_alloc(e, sizeof(float) * (size_t)max_h * e->maxk, &nhad_gpu) : NULL;
    float *nhlast = scratch_alloc(e, sizeof(float) * (size_t)max_h * E, &nhlast_gpu);
    void *nhq = scratch_alloc(e, e->hq_row * (size_t)max_h, &nhq_gpu);
    const xellm_arch arch = e->model->cfg.arch;
    const xellm_model_spec *spec = xellm_model_spec_for(e->model);
    size_t ink_pt = (arch == ARCH_INKLING2 || arch == ARCH_INKLING2_LOOP) && spec && spec->buf_per_tok
                        ? spec->buf_per_tok(e) : 0;
    size_t ink_sz = ink_pt * (size_t)batch;
    float *nink = ink_sz > 0 ? scratch_alloc(e, ink_sz, &nink_gpu) : NULL;
    if (!nx || !nqa || (e->gpu && (!nha || !nhb)) || !nb[0] || !nb[1] || !nb[2] || !nb[3] ||
        !nfa || !nhlast || !nhq || (e->model->had_block && !nhad) || (ink_sz > 0 && !nink)) {
        xellm_gpu_free_host(nhad, nhad_gpu);
        xellm_gpu_free_host(nink, nink_gpu);
        free_scratch_buffers(nx, nx_gpu, nqa, nqa_gpu, nha, nha_gpu, nhb, nhb_gpu,
                             nb, nb_gpu, nfa, nfa_gpu, nhlast, nhlast_gpu, nhq, nhq_gpu);
        return -1;
    }
    if (e->gpu) xellm_gpu_sync(e->gpu);
    xellm_gpu_free_host(e->had, e->had_is_gpu); e->had = nhad; e->had_is_gpu = nhad_gpu;
    xellm_gpu_free_host(e->ink_buf, e->ink_is_gpu);
    free_scratch_buffers(e->act_x, e->x_is_gpu, e->act_q8, e->qa_is_gpu, e->act_f16_buf, e->ha_is_gpu,
                         e->act_f16_buf_b, e->hb_is_gpu, e->scratch_b, e->b_is_gpu, e->act_f32_buf, e->fa_is_gpu, e->hlast, e->hlast_is_gpu, e->head_q8, e->hq_is_gpu);
    e->ink_buf = nink; e->ink_buf_bytes = ink_sz; e->ink_is_gpu = nink_gpu;
    e->act_x = nx; e->x_is_gpu = nx_gpu;
    e->act_q8 = nqa; e->qa_is_gpu = nqa_gpu;
    e->act_f16_buf = nha; e->ha_is_gpu = nha_gpu;
    e->act_f16_buf_b = nhb; e->hb_is_gpu = nhb_gpu;
    for (int i = 0; i < 4; i++) { e->scratch_b[i] = nb[i]; e->b_is_gpu[i] = nb_gpu[i]; }
    e->act_f32_buf = nfa; e->fa_is_gpu = nfa_gpu; e->hlast = nhlast; e->head_q8 = nhq;
    e->hlast_is_gpu = nhlast_gpu; e->hq_is_gpu = nhq_gpu;
    e->max_batch = batch;
    return 0;
}


void xellm_engine_ensure_batch(xellm_engine *e, int need) {
    if (!e->B_auto || need <= e->max_batch) return;
    int cap = engine_max_pow2_batch(e);
    e->B_cap = cap;
    if (e->max_batch >= cap) return;
    int target = 1;
    while (target < need && target < cap) target <<= 1;
    while (target > e->max_batch) {
        if (engine_alloc_scratch(e, target) == 0) return;
        target >>= 1;
    }
}

static int default_act_f16_for_model(const xellm_model *m) {
    const char *q8_env = getenv("XELLM_ACT_Q8");
    if (q8_env && *q8_env) return *q8_env == '0' ? 1 : 0;
    const char *env = getenv("XELLM_ACT_F16");
    if (env && *env) return *env != '0' ? 1 : 0;
    return xellm_arch_profile_for(m)->default_act_f16;
}

static int default_gpu_min_n(const xellm_model *m) {
    const char *s = getenv("XELLM_GPU_MIN_N");
    if (s && *s) {
        int v = atoi(s);
        if (v >= 1) return v;
    }
    const xellm_arch_profile *prof = xellm_arch_profile_for(m);
    if (m && prof->gpu_min_n_repacked > 0 &&
        m->exp_rp_is_gpu && m->repack_exps_mode != XELLM_REPACK_EXPS_OFF) {
        return prof->gpu_min_n_repacked;
    }
    return prof->gpu_min_n > 0 ? prof->gpu_min_n : xellm_gpu_min_n();
}

xellm_engine_cfg xellm_engine_cfg_default(void) {
    return (xellm_engine_cfg){
        .nthreads = 0,
        .max_batch = 0,
        .pin = 1,
        .fp16 = 0,
        .act_f16 = -1,
        .act_f32 = -1,
        .kv_f16 = -1,
        .kv_tq4 = 0,
        .gpu_mode = -1,
        .gpu_min_n = 0,
        .gpu_head = 0,
        .gpu_tg = -1,
        .profile = 0,
        .cpu_list = NULL,
    };
}

xellm_engine *xellm_engine_create(const xellm_model *m, const xellm_engine_cfg *cfg) {
    if (!m) return NULL;
    xellm_engine_cfg def;
    if (!cfg) { def = xellm_engine_cfg_default(); cfg = &def; }
    const xellm_config *c = &m->cfg;
    const int E = c->n_embd, HD = c->n_head * c->head_dim, FF = c->n_ff;
    const int is_ink = (c->arch == ARCH_INKLING2 || c->arch == ARCH_INKLING2_LOOP);
    int has_conv = is_ink;
    for (int l = 0; l < c->n_layer; l++) if (c->kind[l] == L_CONV || c->kind[l] == L_GDN) { has_conv = 1; break; }
    if (E > XELLM_MAXK || HD > XELLM_MAXK || FF > XELLM_MAXK || c->n_ff_exp > XELLM_MAXK || c->ssm_d_inner > XELLM_MAXK || c->head_dim > XELLM_MAX_HEAD_DIM || c->head_dim % QK ||
        (has_conv && (c->conv_k < 2 || c->conv_k > 64)) || HD % QK)
        return NULL;
    int nthreads = cfg->nthreads;
    if (cfg->cpu_list && cfg->cpu_list[0]) {
        int list_n = pool_parse_cpu_list(cfg->cpu_list, NULL, 0);
        if (list_n <= 0) return NULL;
        if (nthreads <= 0) nthreads = list_n;
    } else if (nthreads <= 0) {
        nthreads = pool_default_threads();
    }
    if (nthreads < 1) nthreads = 1;
    xellm_engine *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->model = m; e->n_threads = nthreads;
    const char *mtp_fused_env = getenv("XELLM_MTP_FUSED_FFN");
    e->mtp_fused_ffn = !mtp_fused_env || strcmp(mtp_fused_env, "0") != 0;
    e->fp16 = (cfg->fp16 != 0);
    e->act_f16 = (cfg->act_f16 < 0) ? default_act_f16_for_model(m) : (cfg->act_f16 != 0);
    if (cfg->act_f32 < 0) {
        const char *act_f32_env = getenv("XELLM_ACT_F32");
        e->act_f32 = (act_f32_env && *act_f32_env == '1') ? 1 : 0;
    } else {
        e->act_f32 = (cfg->act_f32 != 0);
    }
    if (cfg->kv_f16 < 0) { e->kv_f16 = 1; e->kv_f16_set = 0; }
    else { e->kv_f16 = (cfg->kv_f16 != 0); e->kv_f16_set = 1; }
    e->kv_tq4 = (cfg->kv_tq4 > 0);
    e->gpu_mode = (cfg->gpu_mode < 0) ? xellm_gpu_env_mode() : cfg->gpu_mode;
    e->gpu_min_n = (cfg->gpu_min_n > 0) ? cfg->gpu_min_n : default_gpu_min_n(m);
    e->gpu_head = (cfg->gpu_head != 0);
    if (cfg->gpu_tg < 0) {
        const char *tg_env = getenv("XELLM_GPU_TG");
        e->gpu_tg = (tg_env && (!strcmp(tg_env, "1") || !strcasecmp(tg_env, "on") || !strcasecmp(tg_env, "true"))) ? 1 : 0;
    } else {
        e->gpu_tg = (cfg->gpu_tg != 0);
    }
    e->prof_on = (cfg->profile != 0);
    {
        const char *gpu_f16_env = getenv("XELLM_GPU_F16");
        int is_q4_0_model = (c->n_layer > 0);
        for (int l = 0; l < c->n_layer && is_q4_0_model; l++) {
            const xellm_layer *L0 = &m->layer[l];
            if ((L0->ffn_gate.w && L0->ffn_gate.type != GT_Q4_0) ||
                (L0->ffn_up.w   && L0->ffn_up.type   != GT_Q4_0) ||
                (L0->ffn_down.w && L0->ffn_down.type != GT_Q4_0)) {
                is_q4_0_model = 0;
            }
        }
        e->gpu_f16_ok = is_q4_0_model ? (gpu_f16_env && *gpu_f16_env == '1')
                                      : (!gpu_f16_env || *gpu_f16_env != '0');
        const char *ev_env = getenv("XELLM_GPU_EVENTS");
        e->gpu_events = (ev_env && *ev_env == '1') ? 1 : 0;
        const char *q4_fuse_env = getenv("XELLM_QWEN4_SHARED_FUSION");
        e->qwen4_shared_fusion = (q4_fuse_env && strcmp(q4_fuse_env, "1") == 0);
        const char *q4_ht_env = getenv("XELLM_QWEN4_HEAD_TIMING");
        e->qwen4_head_timing = (q4_ht_env && strcmp(q4_ht_env, "1") == 0);
        const char *gdn_gpu_env = getenv("XELLM_GDN_GPU");
        e->gdn_gpu = (!gdn_gpu_env || *gdn_gpu_env != '0');
    }
    if (m->repack_is_gpu && xellm_gpu_available() && (!m->had_block || (m->had_block <= 4096 && m->had_sign_is_gpu))) e->gpu = xellm_gpu_new();
    e->dot = quant_pick_q4_kernel(&e->kernel);
    e->dot4 = quant_pick_q4_kernel4();
    e->dot2x4 = quant_pick_q4_kernel2x4();
    e->dot2xN = quant_pick_q4_kernel2xN();
    e->dot8 = quant_pick_q4_kernel8();
    e->dot16 = quant_pick_q4_kernel16();
    e->dot8x4 = quant_pick_q4_kernel8x4();
    e->gemm8 = quant_pick_q4_gemm8();
    e->gemm16 = quant_pick_q4_gemm16();
    e->maxk = imax(imax(E, HD), imax(imax(FF, c->n_ff_exp), c->ssm_d_inner));
    e->maxk = imax(e->maxk, 2 * E);
    e->maxout = imax(imax(3 * E, FF), imax(2 * HD, imax(c->n_kv_head * c->head_dim, c->ssm_conv_channels)));
    if (is_ink) {
        e->maxout = imax(e->maxout, imax(c->n_rel * c->n_head, c->conv_k * c->n_kv_head));
    }
    if (c->arch == ARCH_QWEN4EXP) {
        const int hc_dim = c->hc_count * E;
        const int ple_in = c->ple_n_heads * c->ple_dim;
        e->maxk = imax(e->maxk, imax(hc_dim, imax(ple_in, imax(c->hc_low_rank, c->n_ff_shared))));
        e->maxout = imax(e->maxout, imax(hc_dim, imax(c->ssm_conv_channels + c->ssm_d_inner,
                                                      imax(c->hc_low_rank + c->hc_count,
                                                           imax(c->indexer_n_head * c->indexer_head_dim, c->n_ff_shared)))));
    }
    e->qstride = e->maxk / QK;
    size_t hq_row = (E % 256 == 0) ? (size_t)(E / 256) * sizeof(block_q8K) : 0;
    size_t hq_q8  = (size_t)(E / QK) * sizeof(block_q8);
    e->hq_row = hq_q8 > hq_row ? hq_q8 : hq_row;
    int max_batch = cfg->max_batch;
    if (max_batch <= 0) {
        e->B_auto = 1;
        e->B_cap = engine_max_pow2_batch(e);
        int init_b = 64 < e->B_cap ? 64 : e->B_cap;
        int ok = -1;
        while (init_b >= 1) {
            if ((ok = engine_alloc_scratch(e, init_b)) == 0) break;
            init_b >>= 1;
        }
        if (ok != 0) { xellm_engine_free(e); return NULL; }
    } else {
        e->B_auto = 0;
        e->B_cap = max_batch;
        if (engine_alloc_scratch(e, max_batch) != 0) { xellm_engine_free(e); return NULL; }
    }
    e->tmp = xalloc(sizeof(float) * (size_t)nthreads * E);
    e->inv_freq = xalloc(sizeof(double) * (size_t)(c->head_dim / 2));
    e->inv_freq_swa = xalloc(sizeof(double) * (size_t)(c->head_dim / 2));
    if (e->gpu) {
        size_t if_sz = sizeof(float) * (size_t)(c->head_dim / 2);
        e->inv_freq_f32 = xellm_gpu_alloc_host(if_sz, 64, &e->inv_freq_is_gpu);
        e->inv_freq_swa_f32 = xellm_gpu_alloc_host(if_sz, 64, &e->inv_freq_is_gpu);
    }
    if (!e->tmp || !e->inv_freq || !e->inv_freq_swa) {
        xellm_engine_free(e); return NULL;
    }
    refresh_kernel_desc(e);
    const int rd_glob = c->rope_dim > 0 ? c->rope_dim : c->head_dim;
    const int d_swa = c->head_dim_swa > 0 ? c->head_dim_swa : c->head_dim;
    const int rd_swa = c->rope_dim_swa > 0 ? c->rope_dim_swa : d_swa;
    for (int j = 0; j < c->head_dim / 2; j++) {
        float f = m->rope_freqs ? m->rope_freqs[j] : 1.0f;
        if (!(f > 0.0f)) f = 1.0f;                       /* guards NaN / non-positive factors */
        e->inv_freq[j] = (j < rd_glob / 2) ? (pow((double)c->rope_base, -2.0 * j / rd_glob) / (double)f) : 0.0;
        e->inv_freq_swa[j] = (j < rd_swa / 2) ? pow((double)c->rope_base_swa, -2.0 * j / rd_swa) : 0.0;
        if (e->inv_freq_f32) e->inv_freq_f32[j] = (float)e->inv_freq[j];
        if (e->inv_freq_swa_f32) e->inv_freq_swa_f32[j] = (float)e->inv_freq_swa[j];
    }
    e->pool = pool_create_ex(nthreads, cfg->pin, cfg->cpu_list);
    if (!e->pool) { xellm_engine_free(e); return NULL; }
    return e;
}

xellm_engine *xellm_engine_new_ex(const xellm_model *m, int nthreads, int max_batch, int pin, const char *cpu_list) {
    xellm_engine_cfg cfg = xellm_engine_cfg_default();
    cfg.nthreads = nthreads;
    cfg.max_batch = max_batch;
    cfg.pin = pin;
    cfg.cpu_list = cpu_list;
    return xellm_engine_create(m, &cfg);
}

xellm_engine *xellm_engine_new(const xellm_model *m, int nthreads, int max_batch, int pin) {
    return xellm_engine_new_ex(m, nthreads, max_batch, pin, NULL);
}

void xellm_engine_free(xellm_engine *e) {
    if (!e) return;
    if (e->pool) pool_destroy(e->pool);
    free_scratch_buffers(e->act_x, e->x_is_gpu, e->act_q8, e->qa_is_gpu, e->act_f16_buf, e->ha_is_gpu,
                         e->act_f16_buf_b, e->hb_is_gpu, e->scratch_b, e->b_is_gpu, e->act_f32_buf, e->fa_is_gpu, e->hlast, e->hlast_is_gpu, e->head_q8, e->hq_is_gpu);
    xellm_gpu_free_host(e->head_logits, e->head_logits_is_gpu);
    if (e->gpu) xellm_gpu_free(e->gpu);
    xellm_gpu_free_host(e->inv_freq_f32, e->inv_freq_is_gpu);
    xellm_gpu_free_host(e->inv_freq_swa_f32, e->inv_freq_is_gpu);
    xellm_gpu_free_host(e->ink_buf, e->ink_is_gpu);
    xellm_gpu_free_host(e->q4_buf, e->q4_buf_is_gpu);
    xellm_gpu_free_host(e->moe_stage, e->moe_stage_is_gpu);
    xellm_gpu_free_host(e->gdn_verify, e->gdn_verify_is_gpu);
    free(e->gdn_log);
    xellm_gpu_free_host(e->had, e->had_is_gpu); free(e->tmp); free(e->inv_freq); free(e->inv_freq_swa); free(e);
}
int xellm_engine_gpu_active(const xellm_engine *e) {
    return e && !e->fp16 && e->gpu && e->gpu_mode > 0 && e->model->repack_is_gpu && e->qa_is_gpu &&
           e->b_is_gpu[0] && e->b_is_gpu[1] && e->b_is_gpu[2] && e->b_is_gpu[3];
}
const char *xellm_engine_kernel(const xellm_engine *e) { return e ? e->kernel_desc : ""; }
int xellm_engine_threads(const xellm_engine *e) { return e->n_threads; }
int xellm_engine_batch(const xellm_engine *e) { return e ? e->max_batch : 0; }
int xellm_engine_max_batch(const xellm_engine *e) { return e ? e->B_cap : 0; }
void xellm_engine_set_fp16(xellm_engine *e, int fp16) {
    if (!e) return;
    e->fp16 = (fp16 != 0);
    refresh_kernel_desc(e);
}
void xellm_engine_set_act_f16(xellm_engine *e, int act_f16) {
    if (!e) return;
    if (act_f16 < 0) {
        e->act_f16 = default_act_f16_for_model(e->model);
    } else {
        e->act_f16 = act_f16 != 0;
    }
    refresh_kernel_desc(e);
}
void xellm_engine_set_act_f32(xellm_engine *e, int act_f32) {
    if (!e) return;
    if (act_f32 < 0) {
        const char *env = getenv("XELLM_ACT_F32");
        e->act_f32 = (env && *env == '1') ? 1 : 0;
    } else {
        e->act_f32 = act_f32 != 0;
    }
    refresh_kernel_desc(e);
}
uint32_t xellm_engine_kv_cache_flags(const xellm_engine *e) {
    if (!e) return 0u;
    uint32_t flags = 0u;
    if (e->fp16)    flags |= (1u << 0);
    if (e->act_f16) flags |= (1u << 1);
    if (e->act_f32) flags |= (1u << 2);
    return flags;
}
void xellm_engine_set_gpu(xellm_engine *e, int mode) {
    if (!e) return;
    e->gpu_mode = mode < 0 ? xellm_gpu_env_mode() : mode;
    refresh_kernel_desc(e);
}
void xellm_engine_set_gpu_min_n(xellm_engine *e, int n) {
    if (e) e->gpu_min_n = n > 0 ? n : default_gpu_min_n(e->model);
}
void xellm_engine_set_gpu_head(xellm_engine *e, int enable) {
    if (e) e->gpu_head = enable != 0;
}
void xellm_engine_set_gpu_tg(xellm_engine *e, int enable) {
    if (!e) return;
    if (enable < 0) {
        const char *tg_env = getenv("XELLM_GPU_TG");
        e->gpu_tg = (tg_env && (!strcmp(tg_env, "1") || !strcasecmp(tg_env, "on") || !strcasecmp(tg_env, "true"))) ? 1 : 0;
    } else {
        e->gpu_tg = enable != 0;
    }
}
void xellm_engine_set_kv_f16(xellm_engine *e, int kv_f16) {
    if (!e) return;
    if (kv_f16 < 0) { e->kv_f16 = 1; e->kv_f16_set = 0; }
    else { e->kv_f16 = kv_f16 != 0; e->kv_f16_set = 1; }
}
void xellm_engine_set_kv_tq4(xellm_engine *e, int kv_tq4) {
    if (e) e->kv_tq4 = (kv_tq4 > 0);
}
void xellm_engine_set_profile(xellm_engine *e, int enable) { if (e) e->prof_on = enable != 0; }
void xellm_engine_reset_profile(xellm_engine *e) { if (e) { memset(e->prof, 0, sizeof e->prof); memset(e->q4_prof, 0, sizeof e->q4_prof); memset(&e->mtp_prof, 0, sizeof e->mtp_prof); memset(e->ffn_prof, 0, sizeof e->ffn_prof); memset(&e->ink_moe_prof, 0, sizeof e->ink_moe_prof); } }
static void print_batch_hist(FILE *out, const char *label, const int *hist) {
    fprintf(out, "%s", label);
    for (int i = 1; i <= 16; i++) if (hist[i]) fprintf(out, " %d:%d", i, hist[i]);
    fprintf(out, "\n");
}

void xellm_engine_print_profile(const xellm_engine *e, FILE *out) {
    if (!e || !out) return;
    fprintf(out, "  mtp phases ms: draft=%.3f verify=%.3f rollback=%.3f accept=%.3f fallback=%.3f\n",
            e->mtp_prof.draft_wall*1000, e->mtp_prof.verify_wall*1000, e->mtp_prof.rollback_wall*1000,
            e->mtp_prof.accept_wall*1000, e->mtp_prof.forward_wall*1000);
    fprintf(out, "  mtp nested ms: nextn_trunk=%.3f nextn_head=%.3f selection=%.3f replay=%.3f commit=%.3f replay_calls=%d replay_tokens=%d\n",
            (e->mtp_prof.qwen_total-e->mtp_prof.qwen_head)*1000, e->mtp_prof.qwen_head*1000,
            e->mtp_prof.selection*1000, e->mtp_prof.replay*1000, e->mtp_prof.commit*1000, e->mtp_prof.replay_calls, e->mtp_prof.replay_tokens);
    print_batch_hist(out, "  nextn batch sizes:", e->mtp_prof.qwen_batch);
    for (int role = 0; role < 2; role++) for (int n = 1; n <= 16; n++) {
        if (!e->ffn_prof[role][n].calls) continue;
        fprintf(out, "  ffn detail: role=%s n=%d calls=%d matrices=%d in=%d out=%d prep_ms=%.3f gemm_ms=%.3f weight_bytes=%llu\n",
                role ? "down" : "gate_up", n, e->ffn_prof[role][n].calls,
                e->ffn_prof[role][n].matrices, e->ffn_prof[role][n].in, e->ffn_prof[role][n].out,
                e->ffn_prof[role][n].prep*1000, e->ffn_prof[role][n].gemm*1000,
                e->ffn_prof[role][n].weight_bytes);
    }
    if (e->mtp_prof.drafts) {
        fprintf(out, "  profile mtp: %d draft calls, %d drafted; %d accept calls, %d accepted (excluding input token)\n", e->mtp_prof.drafts, e->mtp_prof.draft_tokens, e->mtp_prof.accepts, e->mtp_prof.accepted_tokens);
        fprintf(out, "    assistant=%.2f ms  assistant_head=%.2f ms  verify_trunk=%.2f ms  verify_head=%.2f ms (totals)\n", 1000 * e->mtp_prof.assistant, 1000 * e->mtp_prof.assistant_head, 1000 * (e->mtp_prof.verify - e->mtp_prof.verify_head), 1000 * e->mtp_prof.verify_head);
        print_batch_hist(out, "    verify batch sizes:", e->mtp_prof.verify_batch);
        fprintf(out, "    timings are wall time; assistant includes pre-projection and layers; verify trunk includes bookkeeping.\n");
    }
    if (e->mtp_prof.dspark_rounds > 0) {
        double inv_r = 1000.0 / e->mtp_prof.dspark_rounds;
        fprintf(out, "  dspark rounds=%d  ingest=%.2f ms (%.2f/rnd)  backbone=%.2f ms (%.2f/rnd)  head=%.2f ms (%.2f/rnd)  markov=%.2f ms (%.2f/rnd)\n",
                e->mtp_prof.dspark_rounds,
                e->mtp_prof.dspark_ingest * 1000.0, e->mtp_prof.dspark_ingest * inv_r,
                e->mtp_prof.dspark_backbone * 1000.0, e->mtp_prof.dspark_backbone * inv_r,
                e->mtp_prof.dspark_head * 1000.0, e->mtp_prof.dspark_head * inv_r,
                e->mtp_prof.dspark_markov * 1000.0, e->mtp_prof.dspark_markov * inv_r);
        print_batch_hist(out, "    verify batch sizes:", e->mtp_prof.verify_batch);
    }
        for (int m = 1; m >= 0; m--) {
            if (!e->prof[m].calls) continue;
            const double inv = 1000.0 / e->prof[m].calls;
            const double tot = (e->prof[m].embed + e->prof[m].norm_q + e->prof[m].mm_conv + e->prof[m].conv +
                                e->prof[m].mm_attn + e->prof[m].qk_prep + e->prof[m].attn_swa + e->prof[m].attn_glob +
                                e->prof[m].mm_ffn + e->prof[m].silu_q + e->prof[m].postnorm + e->prof[m].head) * inv;
            fprintf(out, "  profile %s (%d calls, %d toks, %.2f ms/call):\n"
                         "    mm_ffn=%6.2f ms (%4.1f%%)  mm_conv=%5.2f ms (%4.1f%%)  mm_attn=%5.2f ms (%4.1f%%)  head=%5.2f ms (%4.1f%%)\n"
                         "    attn_g=%6.2f ms (%4.1f%%)  attn_sw=%5.2f ms (%4.1f%%)  conv=%5.2f ms  qk=%5.2f ms  down=%5.2f ms  norm=%5.2f ms\n",
                    m ? "pp" : "tg", e->prof[m].calls, e->prof[m].toks, tot,
                    e->prof[m].mm_ffn * inv, 100.0 * e->prof[m].mm_ffn * inv / tot,
                    e->prof[m].mm_conv * inv, 100.0 * e->prof[m].mm_conv * inv / tot,
                    e->prof[m].mm_attn * inv, 100.0 * e->prof[m].mm_attn * inv / tot,
                    e->prof[m].head * inv, 100.0 * e->prof[m].head * inv / tot,
                    e->prof[m].attn_glob * inv, 100.0 * e->prof[m].attn_glob * inv / tot,
                    e->prof[m].attn_swa * inv, 100.0 * e->prof[m].attn_swa * inv / tot,
                    e->prof[m].conv * inv, e->prof[m].qk_prep * inv,
                    e->prof[m].silu_q * inv, e->prof[m].postnorm * inv);
        }
        for (int m = 1; m >= 0; m--) {
            if (!e->q4_prof[m].calls) continue;
            const double inv = 1000.0 / e->q4_prof[m].calls;
            const double tot = (e->q4_prof[m].hc + e->q4_prof[m].ple + e->q4_prof[m].gdn +
                                e->q4_prof[m].qsa + e->q4_prof[m].moe_route + e->q4_prof[m].moe_exps +
                                e->q4_prof[m].shexp + e->q4_prof[m].head) * inv;
            fprintf(out, "  profile q4 %s (%d calls, %d toks, %.2f ms/call):\n"
                         "    hc=%6.2f ms (%4.1f%%)  ple=%5.2f ms (%4.1f%%)  gdn=%5.2f ms (%4.1f%%)  qsa=%5.2f ms (%4.1f%%)\n"
                         "    moe_route=%5.2f ms (%4.1f%%)  moe_exps=%6.2f ms (%4.1f%%)  shexp=%5.2f ms (%4.1f%%)  head=%5.2f ms (%4.1f%%)\n",
                    m ? "pp" : "tg", e->q4_prof[m].calls, e->q4_prof[m].toks, tot,
                    e->q4_prof[m].hc * inv, 100.0 * e->q4_prof[m].hc * inv / tot,
                    e->q4_prof[m].ple * inv, 100.0 * e->q4_prof[m].ple * inv / tot,
                    e->q4_prof[m].gdn * inv, 100.0 * e->q4_prof[m].gdn * inv / tot,
                    e->q4_prof[m].qsa * inv, 100.0 * e->q4_prof[m].qsa * inv / tot,
                    e->q4_prof[m].moe_route * inv, 100.0 * e->q4_prof[m].moe_route * inv / tot,
                    e->q4_prof[m].moe_exps * inv, 100.0 * e->q4_prof[m].moe_exps * inv / tot,
                    e->q4_prof[m].shexp * inv, 100.0 * e->q4_prof[m].shexp * inv / tot,
                    e->q4_prof[m].head * inv, 100.0 * e->q4_prof[m].head * inv / tot);
        }
    if (e->ink_moe_prof.n_exps > 0) {
        const double calls = e->ink_moe_prof.calls > 0 ? (double)e->ink_moe_prof.calls : 1.0;
        fprintf(out, "  ink_moe_gpu: calls=%d n_batches=%d (%.1f/call) n_exps=%d (%.1f/call)  repack_ms=%.2f  act_pack_ms=%.2f  gpu_moe_ms=%.2f\n",
                e->ink_moe_prof.calls,
                e->ink_moe_prof.n_batches, e->ink_moe_prof.n_batches / calls,
                e->ink_moe_prof.n_exps, e->ink_moe_prof.n_exps / calls,
                e->ink_moe_prof.repack * 1000.0,
                e->ink_moe_prof.act_pack * 1000.0,
                e->ink_moe_prof.gpu_moe * 1000.0);
    }
}


xellm_kv_fmt xellm_engine_want_kv_fmt(const xellm_engine *e) {
    if (e && e->kv_tq4) return XELLM_KV_FMT_TQ4;
    int f16 = e->kv_f16 && (!e->fp16 || e->kv_f16_set);
    return f16 ? XELLM_KV_FMT_F16 : XELLM_KV_FMT_F32;
}

int xellm_engine_want_kv_eb(const xellm_engine *e) {
    xellm_kv_fmt fmt = xellm_engine_want_kv_fmt(e);
    if (fmt == XELLM_KV_FMT_TQ4) return 1;
    return (fmt == XELLM_KV_FMT_F16) ? 2 : 4;
}


static void trace_emit_f32(xellm_fwd_ctx *f, int gpu_sync, int layer, const char *tag, const float *v, int len) {
    if (gpu_sync) xellm_gpu_sync(f->engine->gpu);
    f->session->trace_cb(f->session->trace_user, layer, tag, v, len);
}

static void trace_emit_kv(xellm_fwd_ctx *f, int gpu_sync, int layer, const char *tag, const void *buf, int slot, int n) {
    if (gpu_sync) xellm_gpu_sync(f->engine->gpu);
    float *tmp = xalloc(sizeof(float) * (size_t)n);
    if (!tmp) return;
    if (f->session->kv_fmt == XELLM_KV_FMT_TQ4) {
        const xellm_config *c = f->cfg;
        int kv_h = xellm_layer_kv_head(c, layer);
        int d    = xellm_layer_head_dim(c, layer);
        size_t hb = XELLM_TQ4_HEAD_BYTES(d);
        const uint8_t *row = (const uint8_t *)buf + (size_t)slot * (size_t)kv_h * hb;
        for (int kvh = 0; kvh < kv_h; kvh++) {
            xellm_tq4_unpack_head(row + (size_t)kvh * hb, tmp + (size_t)kvh * d, layer, kvh, d);
        }
    } else if (f->session->kv_eb == 2) {
        const uint16_t *h = (const uint16_t *)buf + (size_t)slot * (size_t)n;
        for (int i = 0; i < n; i++) tmp[i] = lf_f16_to_f32(h[i]);
    } else {
        memcpy(tmp, (const float *)buf + (size_t)slot * (size_t)n, sizeof(float) * (size_t)n);
    }
    f->session->trace_cb(f->session->trace_user, layer, tag, tmp, n);
    free(tmp);
}

static void trace_emit_q8(xellm_fwd_ctx *f, int gpu_sync, int layer, const char *tag, const block_q8 *qb, int n) {
    if (gpu_sync) xellm_gpu_sync(f->engine->gpu);
    float *tmp = xalloc(sizeof(float) * (size_t)n);
    if (!tmp) return;
    const int nb = n / QK;
    for (int b = 0; b < nb; b++) {
        float d = qb[b].d;
        for (int j = 0; j < QK; j++) tmp[b * QK + j] = d * (float)qb[b].qs[j];
    }
    f->session->trace_cb(f->session->trace_user, layer, tag, tmp, n);
    free(tmp);
}


static double interp_pp4(int n, double t128, double t256, double t512, double t1024) {
    if (n <= 0) return t128;
    if (n < 128) {
        double x = (double)n;
        return t128 * (x / (36.0 + 0.71875 * x));
    }
    if (n <= 256)  return t128 + (t256  - t128) * ((double)(n - 128) / 128.0);
    if (n <= 512)  return t256 + (t512  - t256) * ((double)(n - 256) / 256.0);
    if (n <= 1024) return t512 + (t1024 - t512) * ((double)(n - 512) / 512.0);
    return t1024;
}

double xellm_estimate_pp_tps(const xellm_model *m, const xellm_engine *e, int pp_toks, int depth) {
    if (!m) return 500.0;
    const xellm_config *c = &m->cfg;
    if (pp_toks < 1) pp_toks = 1;
    if (depth < 0) depth = 0;

    double model_work = (double)c->n_layer * (double)c->n_embd * (2.0 * (double)c->n_embd + 3.0 * (double)c->n_ff);
    if (model_work <= 0.0) model_work = 1.0;

    int on_gpu = e ? xellm_engine_gpu_active(e) : 0;
    if (on_gpu) {
        double base_tps = 1000.0;
        double ref_work = model_work;
        double depth_scale = 1.0;
        if (c->arch == ARCH_QWEN35) {
            /* Microbenchmark curve: Qwen3.5-9B-Q4_0 (32L, E=4096, FF=12288) */
            base_tps = interp_pp4(pp_toks, 368.24, 402.91, 416.25, 422.56);
            ref_work = 32.0 * 4096.0 * (2.0 * 4096.0 + 3.0 * 12288.0);
            depth_scale = 1.0 / (1.0 + (double)depth / 36000.0);
        } else if (c->arch == ARCH_GEMMA4) {
            /* Microbenchmark curve: gemma-4-12B QAT UD-Q4_K_XL (40L, E=3840, FF=15360) */
            base_tps = interp_pp4(pp_toks, 268.91, 282.70, 288.06, 280.00);
            ref_work = 40.0 * 3840.0 * (2.0 * 3840.0 + 3.0 * 15360.0);
            depth_scale = 1.0 / (1.0 + (double)depth / 7500.0);
        } else {
            /* Microbenchmark curve: LFM3-1.7B Q4_0 (24L, E=2048, FF=7680) */
            base_tps = interp_pp4(pp_toks, 1285.19, 1743.68, 1865.17, 2000.21);
            ref_work = 24.0 * 2048.0 * (2.0 * 2048.0 + 3.0 * 7680.0);
            depth_scale = 1.0 / (1.0 + (double)depth / 16000.0);
        }
        double scale = ref_work / model_work;
        if (scale < 0.05) scale = 0.05;
        if (scale > 20.0) scale = 20.0;
        return base_tps * scale * depth_scale;
    }

    /* CPU microbenchmark curve from RESEARCH.md (LFM3-1.7B, 14 fast cores: B=32..512 -> 143..229 tok/s) */
    double cpu_base;
    if (pp_toks <= 32)       cpu_base = 143.11 * ((double)pp_toks / (8.0 + 0.75 * pp_toks));
    else if (pp_toks <= 64)  cpu_base = 143.11 + (171.87 - 143.11) * ((double)(pp_toks - 32) / 32.0);
    else if (pp_toks <= 128) cpu_base = 171.87 + (198.36 - 171.87) * ((double)(pp_toks - 64) / 64.0);
    else if (pp_toks <= 256) cpu_base = 198.36 + (212.34 - 198.36) * ((double)(pp_toks - 128) / 128.0);
    else                     cpu_base = 228.78;
    double ref_work = 24.0 * 2048.0 * (2.0 * 2048.0 + 3.0 * 7680.0);
    double nt_scale = e ? ((double)e->n_threads / 14.0) : 1.0;
    if (nt_scale < 0.1) nt_scale = 0.1;
    if (nt_scale > 1.5) nt_scale = 1.5;
    double depth_scale = 1.0 / (1.0 + (double)depth / 12000.0);
    return cpu_base * (ref_work / model_work) * nt_scale * depth_scale;
}

/* ---------- Inkling2 / Inkling2-Loop forward ---------- */


static void task_had_params(const xellm_fwd_ctx *f, const qmat *m, int *hb, const int8_t **sign,
                            int *nk, int *rep, int *hd) {
    *hb = m ? m->had_block : 0;
    *sign = m ? m->had_sign : NULL;
    if (*hb && f->layer_w && f->cfg && f->cfg->kind[f->layer] == L_GDN &&
        m == &f->layer_w->out_proj && f->cfg->gdn_v_grouped) {
        *nk = f->cfg->ssm_n_group;
        const int nv = f->cfg->ssm_dt_rank;
        *rep = nv / *nk;
        *hd = m->in / nv;
    } else {
        *nk = *rep = *hd = 0;
    }
}

static int task_had_batch_end(const xellm_fwd_ctx *f, const mm_task *tasks, int i0, int nt,
                              int *hb, const int8_t **sign, int *nk, int *rep, int *hd) {
    const int K = tasks[i0].m->in;
    task_had_params(f, tasks[i0].m, hb, sign, nk, rep, hd);
    int i1 = i0 + 1;
    while (i1 < nt && i1 - i0 < 4) {
        int hb2 = 0, nk2 = 0, rep2 = 0, hd2 = 0;
        const int8_t *sign2 = NULL;
        task_had_params(f, tasks[i1].m, &hb2, &sign2, &nk2, &rep2, &hd2);
        if (hb2 != *hb || sign2 != *sign || nk2 != *nk || rep2 != *rep || hd2 != *hd ||
            tasks[i1].m->in != K)
            break;
        i1++;
    }
    return i1;
}

static int gpu_mm_had_f32(xellm_fwd_ctx *f, const mm_task *tasks, int nt, float *fa_in, int ld_in) {
    xellm_engine *e = f->engine;
    for (int i0 = 0; i0 < nt;) {
        int hb = 0, nk = 0, rep = 0, hd = 0;
        const int8_t *sign = NULL;
        const int i1 = task_had_batch_end(f, tasks, i0, nt, &hb, &sign, &nk, &rep, &hd);
        const int K = tasks[i0].m->in;
        const float *act = fa_in;
        int ld_act = ld_in;
        if (hb != 0) {
            if (xellm_gpu_hadamard_f32(e->gpu, fa_in, ld_in, e->had, K, sign, K, hb, nk, rep, hd, f->n_tok) != 0)
                return -1;
            act = e->had;
            ld_act = K;
        }
        if (xellm_gpu_mm_q_f32_async(e->gpu, tasks + i0, i1 - i0, act, ld_act, f->n_tok) != 0)
            return -1;
        i0 = i1;
    }
    return 0;
}


typedef enum {
    GPU_ACT_NONE = 0,
    GPU_ACT_Q8,
    GPU_ACT_F16,
    GPU_ACT_SYS_F16,
    GPU_ACT_F32,
    GPU_ACT_HAD_Q8,
} gpu_act_mode;

typedef struct {
    const char *name;
    int gpu_act;    /* 1 if activations stay on GPU (fa/ha/qa), 0 for NONE/Q8 */
    int is_f32;     /* 1 for GPU_ACT_F32 */
    int is_pipe;    /* 1 for GPU_ACT_Q8 */
    int is_sys_f16; /* 1 for GPU_ACT_SYS_F16 */
    int is_had_q8;  /* 1 for GPU_ACT_HAD_Q8 */
    int (*mm_had)(xellm_fwd_ctx *f, gpu_act_mode mode, const mm_task *tasks, int nt, void *act, int ld);
} xellm_gpu_act_ops;

static int gpu_mm_had_f32_wrap(xellm_fwd_ctx *f, gpu_act_mode mode, const mm_task *tasks, int nt, void *act, int ld) {
    (void)mode;
    return gpu_mm_had_f32(f, tasks, nt, (float *)act, ld);
}

static int gpu_mm_had_f16(xellm_fwd_ctx *f, gpu_act_mode mode,
                          const mm_task *tasks, int nt, void *ha_in, int ld_in) {
    xellm_engine *e = f->engine;
    const int gpu_sys_f16 = (mode == GPU_ACT_SYS_F16);
    const int gpu_had_q8  = (mode == GPU_ACT_HAD_Q8);
    for (int i0 = 0; i0 < nt;) {
        int hb = 0, nk = 0, rep = 0, hd = 0;
        const int8_t *sign = NULL;
        const int i1 = task_had_batch_end(f, tasks, i0, nt, &hb, &sign, &nk, &rep, &hd);
        const int K = tasks[i0].m->in;
        if (gpu_had_q8 && hb != 0) {
            const int qs128 = K / QK_PTQ1_0;
            if (xellm_gpu_hadamard_f16_q8(e->gpu, ha_in, ld_in, e->act_q8, qs128,
                                        sign, K, hb, nk, rep, hd, f->n_tok) != 0)
                return -1;
            if (xellm_gpu_mm_async(e->gpu, tasks + i0, i1 - i0, e->act_q8, qs128, f->n_tok) != 0)
                return -1;
            i0 = i1;
            continue;
        }
        const void *act = ha_in;
        int ld_act = ld_in;
        if (hb != 0) {
            void *scratch = (ha_in == e->act_f16_buf_b) ? e->act_f16_buf : e->act_f16_buf_b;
            if (xellm_gpu_hadamard_f16(e->gpu, ha_in, ld_in, scratch, K, sign, K, hb, nk, rep, hd, f->n_tok) != 0)
                return -1;
            act = scratch;
            ld_act = K;
        }
        int rc = gpu_sys_f16
                     ? xellm_gpu_mm_f16_async(e->gpu, tasks + i0, i1 - i0, act, ld_act, f->n_tok)
                     : xellm_gpu_mm_q_f16_async(e->gpu, tasks + i0, i1 - i0, act, ld_act, f->n_tok);
        if (rc != 0) return -1;
        i0 = i1;
    }
    return 0;
}

static int gpu_mm_ops_wrap(xellm_fwd_ctx *f, gpu_act_mode mode, const mm_task *tasks, int nt, void *act, int ld) {
    (void)mode; (void)act; (void)ld;
    ops_mm(f, tasks, nt);
    return 0;
}

static const xellm_gpu_act_ops g_gpu_act_ops[] = {
    [GPU_ACT_NONE]    = { "none",    0, 0, 0, 0, 0, gpu_mm_ops_wrap },
    [GPU_ACT_Q8]      = { "q8",      0, 0, 1, 0, 0, gpu_mm_ops_wrap },
    [GPU_ACT_F16]     = { "f16",     1, 0, 0, 0, 0, gpu_mm_had_f16 },
    [GPU_ACT_SYS_F16] = { "sys_f16", 1, 0, 0, 1, 0, gpu_mm_had_f16 },
    [GPU_ACT_F32]     = { "f32",     1, 1, 0, 0, 0, gpu_mm_had_f32_wrap },
    [GPU_ACT_HAD_Q8]  = { "had_q8",  1, 0, 0, 0, 1, gpu_mm_had_f16 },
};

static int gpu_tasks_match_had128(const xellm_fwd_ctx *f, const mm_task *tasks, int nt, const int8_t *qa_sign) {
    for (int i = 0; i < nt; i++) {
        int hb = 0, nk = 0, rep = 0, hd = 0;
        const int8_t *sign = NULL;
        task_had_params(f, tasks[i].m, &hb, &sign, &nk, &rep, &hd);
        if (hb != 128 || sign != qa_sign || rep > 1) return 0;
    }
    return 1;
}



static int gpu_sync_layers(const xellm_fwd_ctx *f, int gpu_layer_events) {
    if (gpu_layer_events && f->session && f->session->layer_cb)
        return xellm_gpu_sync_cb(f->engine->gpu, f->session->layer_cb, f->session->layer_cb_user, f->session->abort_flag) != 0 ? -3 : 0;
    xellm_gpu_sync(f->engine->gpu);
    return 0;
}

static int pipe_fused_postnorm(xellm_fwd_ctx *f, int gpu_pipe, int has_trace, float *res,
                               const float *post_op_w, const float *next_w,
                               float out_scale, int *nq_done) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const int E = c->n_embd;
    if (gpu_pipe && !has_trace && (E % QK) == 0 && next_w &&
        xellm_gpu_fused_add_rmsnorm_q8(e->gpu, e->act_x, E, res, E, post_op_w, next_w,
                                     e->act_q8, E / QK, f->n_tok, E, c->eps, out_scale) == 0) {
        f->qstride = E / QK;
        if (nq_done) *nq_done = 1;
        return 1;
    }
    ops_postnorm_res_scale(f, res, E, post_op_w, out_scale);
    return 0;
}

static void trace_emit_attn_prep(xellm_fwd_ctx *f, int gpu_pipe, int l, int a, int tt,
                                 int hd_l, int kvd_l, const float *q_ptr) {
    int slot = f->cfg->window[l] > 0 ? (f->session->trace_pos % f->session->cap_a[a]) : f->session->trace_pos;
    trace_emit_f32(f, gpu_pipe, l, "attn_q_prep", q_ptr + (size_t)tt * hd_l, hd_l);
    trace_emit_kv(f, 0, l, "attn_k_cache", f->session->k_cache[a], slot, kvd_l);
    trace_emit_kv(f, 0, l, "attn_v_cache", f->session->v_cache[a], slot, kvd_l);
}

static int run_chunk(xellm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits);

static inline void prof_tick(const xellm_fwd_ctx *f, int sync_gpu, double *pt, double *dst) {
    if (!f->engine->prof_on) return;
    if (sync_gpu) xellm_gpu_sync(f->engine->gpu);
    double n = xellm_prof_now();
    *dst += n - *pt;
    *pt = n;
}

static gpu_act_mode select_gpu_act_mode(const xellm_fwd_ctx *f, int *gpu_chunk_out, int *gpu_layer_events_out) {
    const xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const int E = c->n_embd, FF = c->n_ff;
    const int positioned_image = f->session->image_width > 0;
    const int has_trace = (f->session && f->session->trace_cb != NULL);
    const int gpu_active = xellm_engine_gpu_active(e);
    const int gpu_chunk = gpu_active && (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n);
    const int had_gpu_ok = !f->model->had_block || (f->model->had_block <= 4096 && f->model->had_sign_is_gpu && e->had_is_gpu);
    const int gpu_n_ok = f->model->had_block ? (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n) : (f->n_tok >= e->gpu_min_n);
    const int gpu_common = !positioned_image && !has_trace && gpu_active && e->gpu_mode >= 1 &&
                           !e->fp16 && c->head_dim >= 128 && c->head_dim <= XELLM_MAX_HEAD_DIM &&
                           (E % QK) == 0 && (FF % QK) == 0;
    const int gpu_had_ok = gpu_common && had_gpu_ok && !f->kc_override && !f->kv_readonly && gpu_n_ok;
    const int gpu_pipe = !positioned_image && !f->model->had_block && !f->kc_override && !f->kv_readonly &&
                         gpu_active && !e->fp16 && (e->gpu_mode == 2 || f->n_tok >= e->gpu_min_n) &&
                         c->head_dim >= 128 && c->head_dim <= XELLM_MAX_HEAD_DIM && e->gpu_mode >= 1;
    gpu_act_mode mode = GPU_ACT_NONE;
    if (gpu_had_ok && e->act_f32 && e->fa_is_gpu) {
        mode = GPU_ACT_F32;
    } else if (gpu_common && !f->model->had_block && f->model->fp16_b_buf && !e->act_f16 &&
               e->gpu_f16_ok && f->n_tok >= e->gpu_min_n && f->n_tok >= 32 && (E % 64) == 0 && (FF % 64) == 0) {
        mode = GPU_ACT_SYS_F16;
    } else if (gpu_had_ok && e->act_f16) {
        mode = GPU_ACT_F16;
    } else if (gpu_had_ok && f->model->had_block && e->qa_is_gpu) {
        mode = GPU_ACT_HAD_Q8;
    } else if (gpu_pipe) {
        mode = GPU_ACT_Q8;
    }
    *gpu_chunk_out = gpu_chunk;
    *gpu_layer_events_out = (mode != GPU_ACT_NONE) && f->n_tok > 1 && !f->conv_snaps && f->session &&
                            (f->session->layer_cb || e->gpu_events);
    return mode;
}

typedef struct {
    gpu_act_mode mode;
    const xellm_gpu_act_ops *ops;
    void *act_a;
    int sync;
    int qa_ready;
    const int8_t *qa_sign;
    int gdn_on_gpu;
    int trace_on;
    int tt;
    int pm;
    double pt;
} gpu_act_state;

static void gpu_act_mm_dispatch(xellm_fwd_ctx *f, gpu_act_state *st, const mm_task *tasks, int nt, int ld) {
    if (st->ops->gpu_act && st->qa_ready && gpu_tasks_match_had128(f, tasks, nt, st->qa_sign))
        xellm_gpu_mm_async(f->engine->gpu, tasks, nt, f->engine->act_q8, ld / QK_PTQ1_0, f->n_tok);
    else
        st->ops->mm_had(f, st->mode, tasks, nt, st->act_a, ld);
    st->qa_ready = 0;
}

static void gpu_act_postnorm_res(xellm_fwd_ctx *f, gpu_act_state *st,
                                 float *res, const float *post_op_w, const float *next_w,
                                 float out_scale, int next_is_gdn, const qmat *next_had_m) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const int E = c->n_embd;
    st->qa_ready = 0;
    st->qa_sign = NULL;
    if (st->ops->is_f32) {
        xellm_gpu_fused_add_rmsnorm_scale_f32(e->gpu, e->act_x, E, res, E, post_op_w, next_w,
                                            e->act_f32_buf, E, f->n_tok, E, c->eps, out_scale);
        return;
    }
    if (st->ops->is_had_q8 && next_had_m && next_had_m->had_block == 128 && (E % 128) == 0 &&
        xellm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(e->gpu, e->act_x, E, res, E, post_op_w, next_w,
                                                      next_is_gdn ? e->act_f16_buf : NULL, E,
                                                      e->act_q8, E / QK_PTQ1_0, next_had_m->had_sign,
                                                      f->n_tok, E, c->eps, out_scale) == 0) {
        st->qa_ready = 1;
        st->qa_sign = next_had_m->had_sign;
        return;
    }
    xellm_gpu_fused_add_rmsnorm_scale_f16(e->gpu, e->act_x, E, res, E, post_op_w, next_w,
                                        e->act_f16_buf, E, f->n_tok, E, c->eps, out_scale);
}

static float *run_layer_conv(xellm_fwd_ctx *f, gpu_act_state *st) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int E = c->n_embd;
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2];
    mm_task t1[] = { { &L->in_proj, b0, 3 * E } };
    gpu_act_mm_dispatch(f, st, t1, 1, E);
    prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].mm_conv);

    float *cst = f->session->conv + (size_t)f->session->conv_idx[f->layer] * (c->conv_k - 1) * E;
    if (st->ops->is_f32 && !f->conv_snaps) {
        xellm_gpu_short_conv_f32(e->gpu, b0, 3 * E, e->act_f32_buf, E, cst, L->conv, f->n_tok, E, c->conv_k);
    } else if (st->ops->gpu_act && !f->conv_snaps) {
        xellm_gpu_short_conv(e->gpu, b0, 3 * E, e->act_f16_buf, E, cst, L->conv, f->n_tok, E, c->conv_k);
    } else if (!st->ops->is_pipe || f->conv_snaps ||
               xellm_gpu_short_conv_f32(e->gpu, b0, 3 * E, b1, E, cst, L->conv, f->n_tok, E, c->conv_k) != 0) {
        if (st->sync) xellm_gpu_sync(e->gpu);
        ops_conv(f, b0, b1);
        if (st->ops->is_f32) {
            memcpy(e->act_f32_buf, b1, (size_t)f->n_tok * E * sizeof(float));
        } else if (st->ops->gpu_act) {
            xellm_gpu_quant_f16(e->gpu, b1, E, e->act_f16_buf, E, f->n_tok, E);
        }
    }
    prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].conv);
    if (!st->ops->gpu_act) {
        ops_quant(f, b1, E, E);
        prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].norm_q);
    }
    mm_task t2[] = { { &L->out_proj, b2, E } };
    st->ops->mm_had(f, st->mode, t2, 1, st->act_a, E);
    prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].mm_conv);
    return b2;
}

static float *run_layer_gdn(xellm_fwd_ctx *f, gpu_act_state *st) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int l = f->layer, E = c->n_embd;
    const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
    const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    float *dec = b3, *bet = b3 + (size_t)f->n_tok * Hv;

    if (st->ops->is_f32)
        xellm_gpu_gdn_prep_alpha_beta_f32(e->gpu, e->act_f32_buf, E, L->ssm_alpha, L->ssm_beta, L->ssm_dt, L->ssm_a, dec, bet, f->n_tok, E, Hv);
    else if (st->ops->gpu_act)
        xellm_gpu_gdn_prep_alpha_beta(e->gpu, e->act_f16_buf, E, L->ssm_alpha, L->ssm_beta, L->ssm_dt, L->ssm_a, dec, bet, f->n_tok, E, Hv);

    mm_task t1[] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
    gpu_act_mm_dispatch(f, st, t1, 2, E);
    prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].mm_conv);

    const int gi = f->session->gdn_idx[l];
    float *g_conv = f->session->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
    float *g_st   = f->session->gdn + (size_t)gi * Hv * S * S;
    int gdn_gpu_ran = 0;
    if (st->gdn_on_gpu && (st->ops->gpu_act ||
                           (st->ops->is_pipe && xellm_gpu_gdn_prep_alpha_beta_q8(e->gpu, e->act_q8, f->qstride, L->ssm_alpha,
                                                                                L->ssm_beta, L->ssm_dt, L->ssm_a,
                                                                                dec, bet, f->n_tok, E, Hv) == 0))) {
        xellm_gpu_gdn_conv_silu(e->gpu, b0, CC, g_conv, L->conv_t, f->n_tok, CC, c->conv_k);
        xellm_gpu_gdn_l2_norm_qk(e->gpu, b0, CC, f->n_tok, Hk, S, c->eps, 1.0f / sqrtf((float)S));
        if (st->trace_on) trace_emit_f32(f, 1, l, "gdn_qk_v", b0 + (size_t)st->tt * CC, CC);
        xellm_gpu_gdn_recurrence(e->gpu, b0, CC, b0 + Hk * S, CC, b0 + 2 * Hk * S, CC,
                               dec, bet, g_st, b2, DI, f->n_tok, Hk, Hv, S);
        if (st->trace_on) trace_emit_f32(f, 1, l, "gdn_out", b2 + (size_t)st->tt * DI, DI);
        gdn_gpu_ran = 1;
    } else {
        if (st->sync) xellm_gpu_sync(e->gpu);
        if (!st->ops->gpu_act) {
            /* Bonsai CPU norm writes fa; ops_mm rotates a separate scratch copy. */
            if (fw_had_block(f) && !st->ops->is_pipe)
                ops_gdn_prep_from_norm(f, e->act_f32_buf, e->maxk, dec, bet);
            else
                ops_gdn_prep_alpha_beta(f, dec, bet);
        }
        ops_gdn_conv_silu_qk(f, b0, g_conv);
        if (st->trace_on) trace_emit_f32(f, 0, l, "gdn_qk_v", b0 + (size_t)st->tt * CC, CC);
        ops_gdn_step(f, b0, dec, bet, g_st, b2);
        if (st->trace_on) trace_emit_f32(f, 0, l, "gdn_out", b2 + (size_t)st->tt * DI, DI);
    }

    float *out_buf = st->ops->gpu_act ? b0 : b2;
    mm_task t2[] = { { &L->out_proj, out_buf, E } };
    if (st->ops->gpu_act) {
        prof_tick(f, gdn_gpu_ran, &st->pt, &e->prof[st->pm].conv);
        if (st->ops->is_f32) {
            xellm_gpu_gdn_norm_gate(e->gpu, b2, DI, b1, DI, L->ssm_norm, NULL, 0, e->act_f32_buf, DI, NULL, 0, f->n_tok, Hv, S, c->eps);
            gpu_mm_had_f32(f, t2, 1, e->act_f32_buf, DI);
        } else if (st->ops->is_had_q8 && L->out_proj.had_block == 128 && S == 128 && (DI % 128) == 0) {
            int hb_tmp = 0, nk = 0, rep = 0, hd = 0;
            const int8_t *out_sign = NULL;
            task_had_params(f, &L->out_proj, &hb_tmp, &out_sign, &nk, &rep, &hd);
            xellm_gpu_gdn_norm_gate_had128_q8(e->gpu, b2, DI, b1, DI, L->ssm_norm,
                                            e->act_q8, DI / QK_PTQ1_0, out_sign, f->n_tok, Hv, nk, rep, c->eps);
            xellm_gpu_mm_async(e->gpu, t2, 1, e->act_q8, DI / QK_PTQ1_0, f->n_tok);
        } else {
            xellm_gpu_gdn_norm_gate(e->gpu, b2, DI, b1, DI, L->ssm_norm, e->act_f16_buf, DI, NULL, 0, NULL, 0, f->n_tok, Hv, S, c->eps);
            gpu_mm_had_f16(f, st->mode, t2, 1, e->act_f16_buf, DI);
        }
    } else {
        if (gdn_gpu_ran) {
            xellm_gpu_gdn_norm_gate(e->gpu, b2, DI, b1, DI, L->ssm_norm, NULL, 0, NULL, 0,
                                  e->act_q8, DI / QK, f->n_tok, Hv, S, c->eps);
            f->qstride = DI / QK;
            prof_tick(f, 1, &st->pt, &e->prof[st->pm].conv);
        } else {
            prof_tick(f, 0, &st->pt, &e->prof[st->pm].conv);
            ops_gdn_norm_gate(f, b2, b1, b0);
            ops_quant(f, b0, DI, DI);
            prof_tick(f, 0, &st->pt, &e->prof[st->pm].norm_q);
        }
        if (st->trace_on) trace_emit_q8(f, st->ops->is_pipe, l, "gdn_q8", e->act_q8 + (size_t)st->tt * f->qstride, DI);
        ops_mm(f, t2, 1);
    }
    prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].mm_conv);
    if (st->trace_on) trace_emit_f32(f, st->ops->is_pipe, l, "gdn_o", out_buf + (size_t)st->tt * E, E);
    return out_buf;
}

static float *run_layer_attn(xellm_fwd_ctx *f, gpu_act_state *st) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int l = f->layer, E = c->n_embd;
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    const int kv_l = xellm_layer_kv_head(c, l), d_l = xellm_layer_head_dim(c, l);
    const int hd_l = c->n_head * d_l, kvd_l = kv_l * d_l;
    const int q_mult = c->q_gate[l] ? 2 : 1;

    mm_task t1[4];
    int nt1 = 0;
    t1[nt1++] = (mm_task){ &L->q, b0, q_mult * hd_l };
    t1[nt1++] = (mm_task){ &L->k, b1, kvd_l };
    if (L->v.w)    t1[nt1++] = (mm_task){ &L->v, b2, kvd_l };
    if (L->gate.w) t1[nt1++] = (mm_task){ &L->gate, b3, c->n_head };
    gpu_act_mm_dispatch(f, st, t1, nt1, E);
    if (st->ops->gpu_act || st->ops->is_pipe) prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].mm_attn);

    const float *v_in = L->v.w ? b2 : b1;
    float *q_ptr = b0;
    const float *g_in = L->gate.w ? b3 : NULL;
    int ld_gate = c->n_head;
    int a = f->session->attn_idx[l];
    if (c->q_gate[l]) {
        if (st->sync) xellm_gpu_split_q_gate(e->gpu, b0, 2 * hd_l, b3, hd_l, f->n_tok, c->n_head, d_l);
        else          ops_split_q_gate(f, b0, b3, hd_l);
        q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
    }
    if (!st->ops->gpu_act && !st->ops->is_pipe) prof_tick(f, 0, &st->pt, &e->prof[st->pm].mm_attn);
    if (st->trace_on) {
        trace_emit_f32(f, st->ops->is_pipe, l, "attn_q_pre", q_ptr + (size_t)st->tt * hd_l, hd_l);
        trace_emit_f32(f, 0, l, "attn_k_pre", b1 + (size_t)st->tt * kvd_l, kvd_l);
    }
    if (st->sync) {
        const float *ifreq = c->window[l] ? e->inv_freq_swa_f32 : e->inv_freq_f32;
        const int r_dim = c->window[l] ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : d_l)
                                       : (c->rope_dim > 0 ? c->rope_dim : d_l);
        if (f->session->kv_fmt == XELLM_KV_FMT_TQ4) {
            xellm_gpu_attn_qk_prep_tq4(e->gpu, q_ptr, hd_l, b1, kvd_l, v_in, kvd_l, L->q_norm, L->k_norm,
                                     ifreq, f->session->k_cache[a], f->session->v_cache[a], f->pos0, c->window[l], f->session->cap_a[a],
                                     f->n_tok, c->n_head, kv_l, d_l, c->eps, c->v_norm, r_dim, l);
            prof_tick(f, 1, &st->pt, &e->prof[st->pm].qk_prep);
            if (st->trace_on) trace_emit_attn_prep(f, 1, l, a, st->tt, hd_l, kvd_l, q_ptr);
            float sc = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)d_l);
            if (st->ops->gpu_act) {
                xellm_gpu_attn_flash_tq4(e->gpu, q_ptr, hd_l, f->session->k_cache[a], f->session->v_cache[a], g_in, ld_gate,
                                       st->ops->is_f32 ? e->act_f32_buf : NULL, hd_l, st->ops->is_f32 ? NULL : e->act_f16_buf,
                                       NULL, 0, f->pos0, c->window[l], f->session->cap_a[a], sc, f->n_tok, c->n_head, kv_l, d_l, l);
            } else {
                f->qstride = hd_l / QK;
                xellm_gpu_attn_flash_tq4(e->gpu, q_ptr, hd_l, f->session->k_cache[a], f->session->v_cache[a], g_in, ld_gate,
                                       b2, hd_l, NULL, e->act_q8, f->qstride,
                                       f->pos0, c->window[l], f->session->cap_a[a], sc, f->n_tok, c->n_head, kv_l, d_l, l);
            }
        } else {
            xellm_gpu_attn_qk_prep_rope(e->gpu, q_ptr, hd_l, b1, kvd_l, v_in, kvd_l, L->q_norm, L->k_norm,
                                      ifreq, f->session->k_cache[a], f->session->v_cache[a], f->pos0, c->window[l], f->session->cap_a[a],
                                      f->n_tok, c->n_head, kv_l, d_l, c->eps, c->v_norm, r_dim);
            prof_tick(f, 1, &st->pt, &e->prof[st->pm].qk_prep);
            if (st->trace_on) trace_emit_attn_prep(f, 1, l, a, st->tt, hd_l, kvd_l, q_ptr);
            float sc = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)d_l);
            if (st->ops->gpu_act) {
                xellm_gpu_attn_flash(e->gpu, q_ptr, hd_l, f->session->k_cache[a], f->session->v_cache[a], g_in, ld_gate,
                                   st->ops->is_f32 ? e->act_f32_buf : NULL, hd_l, st->ops->is_f32 ? NULL : e->act_f16_buf,
                                   f->pos0, c->window[l], f->session->cap_a[a], sc, f->n_tok, c->n_head, kv_l, d_l);
            } else {
                f->qstride = hd_l / QK;
                xellm_gpu_attn_flash_q8(e->gpu, q_ptr, hd_l, f->session->k_cache[a], f->session->v_cache[a], g_in, ld_gate,
                                      b2, hd_l, NULL, e->act_q8, f->qstride,
                                      f->pos0, c->window[l], f->session->cap_a[a], sc, f->n_tok, c->n_head, kv_l, d_l);
            }
        }
    } else {
        ops_qk_prep(f, q_ptr, b1, v_in);
        prof_tick(f, 0, &st->pt, &e->prof[st->pm].qk_prep);
        if (st->trace_on) trace_emit_attn_prep(f, 0, l, a, st->tt, hd_l, kvd_l, q_ptr);
        ops_attention_ex(f, q_ptr, g_in, ld_gate, b2);
    }
    prof_tick(f, st->sync, &st->pt, c->window[l] ? &e->prof[st->pm].attn_swa : &e->prof[st->pm].attn_glob);
    if (!st->ops->gpu_act) {
        if (!st->ops->is_pipe) ops_quant(f, b2, hd_l, hd_l);
        if (st->trace_on) trace_emit_q8(f, st->ops->is_pipe, l, "attn_out_q8", e->act_q8 + (size_t)st->tt * f->qstride, hd_l);
        prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].norm_q);
    }
    mm_task t2[] = { { &L->o, b0, E } };
    st->ops->mm_had(f, st->mode, t2, 1, st->act_a, hd_l);
    prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].mm_attn);
    if (st->trace_on) trace_emit_f32(f, st->ops->is_pipe, l, "attn_o", b0 + (size_t)st->tt * E, E);
    return b0;
}

static void run_layer_ffn(xellm_fwd_ctx *f, gpu_act_state *st, int ffn_fused_ptq) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int E = c->n_embd, FF = c->n_ff;
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    mm_task t4[] = { { &L->ffn_down, b2, E } };
    const int is_q4_pair = (L->ffn_gate.type == GT_Q4_0 && L->ffn_up.type == GT_Q4_0 &&
                            !L->ffn_gate.had_block && !L->ffn_up.had_block);

    if (st->ops->is_f32) {
        float *ffn_in = b0;
        if (is_q4_pair) {
            xellm_gpu_mm_q4_f32_gate_up_act_async(e->gpu, &L->ffn_gate, &L->ffn_up, e->act_f32_buf, E, b0, FF, f->n_tok, c->ffn_act);
        } else {
            mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
            gpu_mm_had_f32(f, t3, 2, e->act_f32_buf, E);
            xellm_gpu_act_mul_f32(e->gpu, b0, FF, b1, FF, b3, FF, f->n_tok, FF, c->ffn_act);
            ffn_in = b3;
        }
        prof_tick(f, 1, &st->pt, &e->prof[st->pm].mm_ffn);
        gpu_mm_had_f32(f, t4, 1, ffn_in, FF);
    } else if (st->ops->gpu_act) {
        if (st->ops->is_sys_f16) {
            xellm_gpu_gemm_gate_up_act_f16_async(e->gpu, e->act_f16_buf, E, L->ffn_gate.fp16_b, L->ffn_up.fp16_b,
                                               e->act_f16_buf_b, FF, f->n_tok, E, FF, c->ffn_act);
        } else if (is_q4_pair) {
            xellm_gpu_mm_q4_f16_gate_up_act_async(e->gpu, &L->ffn_gate, &L->ffn_up, e->act_f16_buf, E, e->act_f16_buf_b, FF, f->n_tok, c->ffn_act);
        } else if (ffn_fused_ptq) {
            xellm_gpu_mm_ptq1_0_q8_gate_up_silu_had128_async(e->gpu, &L->ffn_gate, &L->ffn_up,
                                                           e->act_q8, E / QK_PTQ1_0, (block_q8 *)e->act_f16_buf_b, FF / QK_PTQ1_0,
                                                           L->ffn_down.had_sign, f->n_tok, c->ffn_act);
        } else {
            mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
            gpu_mm_had_f16(f, st->mode, t3, 2, e->act_f16_buf, E);
            xellm_gpu_act_mul_f16(e->gpu, b0, FF, b1, FF, e->act_f16_buf_b, FF, f->n_tok, FF, c->ffn_act);
        }
        prof_tick(f, 1, &st->pt, &e->prof[st->pm].mm_ffn);
        if (ffn_fused_ptq)
            xellm_gpu_mm_async(e->gpu, t4, 1, (const block_q8 *)e->act_f16_buf_b, FF / QK_PTQ1_0, f->n_tok);
        else
            gpu_mm_had_f16(f, st->mode, t4, 1, e->act_f16_buf_b, FF);
    } else if (st->ops->is_pipe && L->ffn_gate.type == GT_Q4_0 && L->ffn_up.type == GT_Q4_0 &&
               xellm_gpu_gemm_q4_gate_up_act_async(e->gpu, L->ffn_gate.qs, L->ffn_gate.d,
                                                 L->ffn_up.qs, L->ffn_up.d,
                                                 e->act_q8, f->qstride, (block_q8 *)b0, FF / QK,
                                                 f->n_tok, E, FF, c->ffn_act) == 0) {
        prof_tick(f, 1, &st->pt, &e->prof[st->pm].mm_ffn);
        if (xellm_gpu_mm_async(e->gpu, t4, 1, (const block_q8 *)b0, FF / QK, f->n_tok) != 0) {
            xellm_gpu_sync(e->gpu);
            block_q8 *saved_qa = e->act_q8;
            e->act_q8 = (block_q8 *)b0;
            f->qstride = FF / QK;
            ops_mm(f, t4, 1);
            e->act_q8 = saved_qa;
        }
    } else if (!st->ops->is_pipe && !st->trace_on && f->n_tok == 1 && e->mtp_fused_ffn &&
               ops_ffn_gate_up_quant(f, &L->ffn_gate, &L->ffn_up, c->ffn_act, (block_q8 *)b0) == 0) {
        prof_tick(f, 0, &st->pt, &e->prof[st->pm].mm_ffn);
        block_q8 *saved_qa = e->act_q8;
        int saved_qs = f->qstride;
        e->act_q8 = (block_q8 *)b0;
        f->qstride = FF / QK;
        ops_mm(f, t4, 1);
        e->act_q8 = saved_qa;
        f->qstride = saved_qs;
    } else {
        mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
        ops_mm(f, t3, 2);     prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].mm_ffn);
        ops_act_mul_quant(f, b0, b1, FF, c->ffn_act); prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].silu_q);
        ops_mm(f, t4, 1);
    }
    prof_tick(f, st->sync, &st->pt, &e->prof[st->pm].mm_ffn);
}

int run_chunk_default(xellm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits) {
    xellm_engine *e = f->engine;
    const xellm_config *c = f->cfg;
    const int E = c->n_embd, FF = c->n_ff;
    int gpu_chunk = 0, gpu_layer_events = 0;
    const gpu_act_mode mode = select_gpu_act_mode(f, &gpu_chunk, &gpu_layer_events);
    const xellm_gpu_act_ops *ops = &g_gpu_act_ops[mode];
    const int has_trace = (f->session && f->session->trace_cb != NULL);
    gpu_act_state st = {
        .mode = mode, .ops = ops,
        .act_a = ops->is_f32 ? (void *)e->act_f32_buf : (void *)e->act_f16_buf,
        .sync = (mode != GPU_ACT_NONE),
        .gdn_on_gpu = (!f->conv_snaps && e->gdn_gpu),
        .pm = f->n_tok > 1 ? 1 : 0,
        .pt = e->prof_on ? xellm_prof_now() : 0.0,
    };

    pool_set_spin(e->pool, !gpu_chunk);
    if (gpu_chunk) pool_park(e->pool);

    if (e->prof_on) { e->prof[st.pm].calls++; e->prof[st.pm].toks += f->n_tok; }
    if (embd) memcpy(e->act_x, embd, (size_t)f->n_tok * E * sizeof(float));
    else      ops_embed(f, tok);
    prof_tick(f, st.sync, &st.pt, &e->prof[st.pm].embed);

    if (gpu_layer_events) xellm_gpu_events_reset(e->gpu, c->n_layer);

    if (ops->gpu_act) {
        if (ops->is_f32) {
            xellm_gpu_rmsnorm_f32(e->gpu, e->act_x, E, f->model->layer[0].attn_norm, e->act_f32_buf, E, f->n_tok, E, c->eps);
        } else {
            if (ops->is_had_q8 && f->model->had_block == 128 && c->n_layer > 0 && (E % 128) == 0) {
                const xellm_layer *L0 = &f->model->layer[0];
                const qmat *m0 = (c->kind[0] == L_ATTN) ? &L0->q : &L0->in_proj;
                if (m0->had_block == 128 &&
                    xellm_gpu_rmsnorm_f16_had128_q8(e->gpu, e->act_x, E, L0->attn_norm,
                                                  (c->kind[0] == L_GDN) ? e->act_f16_buf : NULL, E,
                                                  e->act_q8, E / QK_PTQ1_0, m0->had_sign,
                                                  f->n_tok, E, c->eps) == 0) {
                    st.qa_ready = 1;
                    st.qa_sign = m0->had_sign;
                }
            }
            if (!st.qa_ready)
                xellm_gpu_rmsnorm_f16(e->gpu, e->act_x, E, f->model->layer[0].attn_norm, e->act_f16_buf, E, f->n_tok, E, c->eps);
        }
    }

    int norm_q_ready = 0;
    for (int l = 0; l < c->n_layer; l++) {
        if (f->session && f->session->abort_flag &&
            (*f->session->abort_flag >= 2 || (f->n_tok > 1 && !f->conv_snaps && *f->session->abort_flag))) {
            if (st.sync) xellm_gpu_sync(e->gpu);
            return -3;
        }
        const xellm_layer *L = &f->model->layer[l];
        f->layer_w = L; f->layer = l;
        st.trace_on = (f->session && f->session->trace_cb && f->session->trace_pos >= f->pos0 && f->session->trace_pos < f->pos0 + f->n_tok);
        st.tt = st.trace_on ? (f->session->trace_pos - f->pos0) : 0;
        const float *post_op_w = L->ffn_norm ? L->post_attn_norm : NULL;
        const float *ffn_in_w  = L->ffn_norm ? L->ffn_norm : L->post_attn_norm;

        if (!ops->gpu_act) {
            if (!norm_q_ready) { ops_norm_quant(f, e->act_x, E, L->attn_norm); prof_tick(f, st.sync, &st.pt, &e->prof[st.pm].norm_q); }
            norm_q_ready = 0;
            if (st.trace_on) trace_emit_q8(f, ops->is_pipe, l, "norm_q8", e->act_q8 + (size_t)st.tt * f->qstride, E);
        }

        float *res;
        if (c->kind[l] == L_CONV)     res = run_layer_conv(f, &st);
        else if (c->kind[l] == L_GDN) res = run_layer_gdn(f, &st);
        else                          res = run_layer_attn(f, &st);

        const int ffn_fused_ptq = ops->is_had_q8 &&
                                  L->ffn_gate.type == GT_PTQ1_0 && L->ffn_up.type == GT_PTQ1_0 &&
                                  L->ffn_down.type == GT_PTQ1_0 &&
                                  L->ffn_gate.had_block == 128 && L->ffn_up.had_block == 128 &&
                                  L->ffn_down.had_block == 128 &&
                                  L->ffn_gate.had_sign == L->ffn_up.had_sign &&
                                  (E % 128) == 0 && (FF % 128) == 0;
        int ffn_nq_done = 0;
        if (ops->gpu_act) {
            gpu_act_postnorm_res(f, &st, res, post_op_w, ffn_in_w, 1.0f, 0,
                                 ffn_fused_ptq ? &L->ffn_gate : NULL);
            st.qa_ready = 0; st.qa_sign = NULL;
        } else {
            pipe_fused_postnorm(f, ops->is_pipe, has_trace, res, post_op_w, ffn_in_w, 1.0f, &ffn_nq_done);
        }
        prof_tick(f, st.sync, &st.pt, &e->prof[st.pm].postnorm);
        if (st.trace_on) trace_emit_f32(f, ops->is_pipe, l, "post_attn", e->act_x + (size_t)st.tt * E, E);

        if (!ops->gpu_act && !ffn_nq_done) {
            ops_norm_quant(f, e->act_x, E, ffn_in_w);
            prof_tick(f, st.sync, &st.pt, &e->prof[st.pm].norm_q);
        }
        run_layer_ffn(f, &st, ffn_fused_ptq);

        const float out_scale = L->out_scale ? *L->out_scale : 1.0f;
        if (ops->gpu_act) {
            const float *next_w = l + 1 < c->n_layer ? f->model->layer[l + 1].attn_norm : f->model->out_norm;
            const xellm_layer *L1 = l + 1 < c->n_layer ? &f->model->layer[l + 1] : NULL;
            const qmat *m1 = L1 ? ((c->kind[l + 1] == L_ATTN) ? &L1->q : &L1->in_proj) : NULL;
            const int next_gdn = (l + 1 < c->n_layer && c->kind[l + 1] == L_GDN);
            gpu_act_postnorm_res(f, &st, e->scratch_b[2], L->post_ffn_norm, next_w, out_scale, next_gdn, m1);
        } else {
            pipe_fused_postnorm(f, ops->is_pipe, has_trace, e->scratch_b[2], L->post_ffn_norm,
                                l + 1 < c->n_layer ? f->model->layer[l + 1].attn_norm : NULL,
                                out_scale, &norm_q_ready);
        }
        prof_tick(f, st.sync, &st.pt, &e->prof[st.pm].postnorm);
        if (st.trace_on) {
            trace_emit_f32(f, ops->is_pipe, l, "ffn_down", e->scratch_b[2] + (size_t)st.tt * E, E);
            trace_emit_f32(f, ops->is_pipe, l, "post_ffn", e->act_x + (size_t)st.tt * E, E);
        }
        if (gpu_layer_events) {
            xellm_gpu_signal_layer(e->gpu, l);
        } else if (!ops->gpu_act && !ops->is_pipe && f->n_tok > 1 && !f->conv_snaps && f->session && f->session->layer_cb) {
            f->session->layer_cb(f->session->layer_cb_user, l + 1, c->n_layer);
        }
    }
    /* A speculative GPU head can follow the trunk without a host barrier.
     * ops_head synchronizes before CPU fallback and before returning logits. */
    if (ops->gpu_act || (ops->is_pipe && (!e->gpu_head || !logits || !f->all_logits || (gpu_layer_events && f->session && f->session->layer_cb)))) {
        if (gpu_sync_layers(f, gpu_layer_events) != 0) return -3;
        prof_tick(f, st.sync, &st.pt, &e->prof[st.pm].mm_ffn);
    }
    if (f->session && f->session->abort_flag &&
        (*f->session->abort_flag >= 2 || (f->n_tok > 1 && !f->conv_snaps && *f->session->abort_flag))) {
        if (st.sync) xellm_gpu_sync(e->gpu);
        return -3;
    }
    if (logits) { ops_head(f, logits); prof_tick(f, st.sync, &st.pt, &e->prof[st.pm].head); }
    if (f->session && f->session->abort_flag && *f->session->abort_flag >= 2) return -3;
    return 0;
}


static int run_chunk(xellm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits) {
    return xellm_model_spec_for(f->model)->run_chunk(f, tok, embd, logits);
}

static int xellm_forward_impl(xellm_session *s, const int32_t *tokens, int n, float *logits) {
    xellm_engine *e = s->engine; const xellm_model *m = e->model; const xellm_config *c = &m->cfg;
    if (n < 1 || !tokens) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return -1;
    if (n > s->ctx - s->pos) return -2;
    xellm_gdn_verify_commit(s);
    if (s->mtp_pend_n > 0) xellm_mtp_flush_pending(s);
    xellm_engine_ensure_batch(e, n);
    if (xellm_session_reserve(s, s->pos + n)) return -2;
    if (s->mtp_on && xellm_mtp_is_nextn(m) && xellm_mtp_ensure_h_buf(s, e->max_batch + 2)) return -2;
    if (s->dspark && xellm_dspark_ensure_tap(s->dspark, e->max_batch)) return -2;
    for (int off = 0; off < n; off += e->max_batch) {
        if (s->abort_flag && *s->abort_flag) return -3;
        int cn = n - off < e->max_batch ? n - off : e->max_batch;
        xellm_fwd_ctx f = { 0 };
        f.engine = e; f.session = s; f.model = m; f.cfg = c; f.n_tok = cn; f.pos0 = s->pos;
        if (s->dspark) {
            f.dspark_tap = s->dspark->tap_buf;
            f.dspark_target_layers = s->dspark->model->target_layers;
            f.dspark_n_taps = s->dspark->model->n_target_layers;
        }
        if (s->mtp_on && m->mtp.kind == XELLM_MTP_QWEN4EXP_NEXTN) {
            f.mtp_h_out = s->mtp_h_buf + (size_t)xellm_mtp_h_dim(m);
        }
        if (run_chunk(&f, tokens + off, NULL, (off + cn == n) ? logits : NULL) != 0) return -3;
        if (s->dspark) {
            xellm_dspark_ingest_hidden(s, s->dspark->tap_buf, cn, s->pos);
        }
        if (s->mtp_on) {
            const int E = c->n_embd;
            if (m->mtp.kind == XELLM_MTP_GEMMA4_AST) {
                if (off + cn == n) {
                    if (logits != NULL && !e->fp16)
                        memcpy(s->mtp_pending_h, e->hlast, sizeof(float) * (size_t)E);
                    else
                        ops_rmsnorm(e->act_x + (size_t)(cn - 1) * E, m->out_norm, s->mtp_pending_h, E, c->eps);
                    s->mtp_has_pending = 1;
                }
            } else if (xellm_mtp_is_nextn(m)) {
                const int H = xellm_mtp_h_dim(m);
                if (m->mtp.kind == XELLM_MTP_QWEN35_NEXTN) {
                    for (int t = 0; t < cn; t++)
                        ops_rmsnorm(e->act_x + (size_t)t * E, m->out_norm, s->mtp_h_buf + (size_t)(t + 1) * H, E, c->eps);
                }
                if (s->mtp_has_pending) {
                    memcpy(s->mtp_h_buf, s->mtp_pending_h, sizeof(float) * (size_t)H);
                    int base_mtp = s->pos > 0 ? s->pos - 1 : 0;
                    int skip0 = 0;
                    if (off == 0 && s->mtp_draft0_tok == tokens[0] && s->mtp_draft0_pos == base_mtp &&
                        s->mtp_pos >= base_mtp + 1) {
                        s->mtp_pos = base_mtp + 1;
                        skip0 = 1;
                    } else if (off == 0) {
                        s->mtp_pos = base_mtp;
                    }
                    if (cn - skip0 > 0) {
                        xellm_mtp_run_nextn(s, tokens + off + skip0, s->mtp_h_buf + (size_t)skip0 * H,
                                      cn - skip0, s->mtp_pos, NULL, NULL);
                        s->mtp_pos += (cn - skip0);
                    }
                } else if (cn > 1) {
                    xellm_mtp_run_nextn(s, tokens + off + 1, s->mtp_h_buf + H, cn - 1, s->mtp_pos, NULL, NULL);
                    s->mtp_pos += (cn - 1);
                }
                memcpy(s->mtp_pending_h, s->mtp_h_buf + (size_t)cn * H, sizeof(float) * (size_t)H);
                s->mtp_has_pending = 1;
                s->mtp_draft0_tok = -1;
                s->mtp_draft0_pos = -1;
            }
        }
        for (int i = 0; i < cn; i++)
            s->prefix_hash[s->pos + i + 1] = (s->prefix_hash[s->pos + i] ^ (uint64_t)(tokens[off + i] + 1)) * FNV_PRIME;
        s->pos += cn;
    }
    return 0;
}


int xellm_forward(xellm_session *s, const int32_t *tokens, int n, float *logits) {
    xellm_engine *e = s ? s->engine : NULL;
    double start = e && e->prof_on ? xellm_prof_now() : 0;
    if (e) pool_enter(e->pool);
    int rc = xellm_forward_impl(s, tokens, n, logits);
    if (e) pool_leave(e->pool);
    if (e && e->prof_on) e->mtp_prof.forward_wall += xellm_prof_now() - start;
    return rc;
}

int xellm_forward_embd(xellm_session *s, const float *embd, int n, float *logits) {
    if (!s || !embd || n < 1) return -1;
    xellm_engine *e = s->engine; const xellm_model *m = e->model; const xellm_config *c = &m->cfg;
    if (n > s->ctx - s->pos) return -2;
    xellm_engine_ensure_batch(e, n);
    if (xellm_session_reserve(s, s->pos + n)) return -2;
    const int E = c->n_embd;
    pool_enter(e->pool);
    int rc = 0;
    for (int off = 0; off < n; off += e->max_batch) {
        if (s->abort_flag && *s->abort_flag) { rc = -3; break; }
        int cn = n - off < e->max_batch ? n - off : e->max_batch;
        xellm_fwd_ctx f = { 0 };
        f.engine = e; f.session = s; f.model = m; f.cfg = c; f.n_tok = cn; f.pos0 = s->pos;
        if (run_chunk(&f, NULL, embd + (size_t)off * E, (off + cn == n) ? logits : NULL) != 0) { rc = -3; break; }
        for (int i = 0; i < cn; i++) {
            const uint32_t *bits = (const uint32_t *)(embd + (size_t)(off + i) * E);
            uint64_t h = s->prefix_hash[s->pos + i];
            for (int k = 0; k < E; k += 8) h = (h ^ (uint64_t)bits[k]) * FNV_PRIME;
            s->prefix_hash[s->pos + i + 1] = h;
        }
        s->pos += cn;
    }
    pool_leave(e->pool);
    return rc;
}


static int xellm_forward_spec_impl(xellm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps) {
    xellm_engine *e = s->engine; const xellm_model *m = e->model; const xellm_config *c = &m->cfg;
    if (n < 1 || !tokens) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return -1;
    if (n > s->ctx - s->pos) return -2;
    xellm_gdn_verify_commit(s);
    if (s->mtp_pend_n > 0) xellm_mtp_flush_pending(s);
    xellm_engine_ensure_batch(e, n);
    if (xellm_session_reserve(s, s->pos + n)) return -2;
    if (s->mtp_on && xellm_mtp_ensure_h_buf(s, n)) return -2;
    if (s->dspark && xellm_dspark_ensure_tap(s->dspark, n)) return -2;
    const int cov_gdn = (conv_snaps != NULL && s->n_gdn > 0);
    if (cov_gdn && xellm_gdn_verify_ensure(s, n) != 0) return -2;
    const int pos_before = s->pos;
    double mtp_t = e->prof_on && s->mtp_on ? xellm_prof_now() : 0;
    double mtp_head = e->prof_on && s->mtp_on ? e->prof[0].head + e->prof[1].head : 0;
    s->mtp_h_n = 0;
    s->dspark_tap_pos0 = pos_before;
    s->dspark_tap_n = s->dspark ? n : 0;
    const size_t snap_bytes = xellm_session_conv_bytes(s);
    const size_t conv_floats = snap_bytes / sizeof(float);
    for (int off = 0; off < n; off += e->max_batch) {
        if (s->abort_flag && *s->abort_flag) return -3;
        int cn = n - off < e->max_batch ? n - off : e->max_batch;
        xellm_fwd_ctx f = { 0 };
        f.engine = e; f.session = s; f.model = m; f.cfg = c; f.n_tok = cn; f.pos0 = s->pos;
        f.all_logits = (logits != NULL);
        f.conv_snaps = conv_snaps ? conv_snaps + (size_t)off * conv_floats : NULL;
        f.conv_bytes = snap_bytes;
        if (s->dspark) {
            const int n_taps = s->dspark->model->n_target_layers;
            f.dspark_tap = s->dspark->tap_buf + (size_t)off * n_taps * c->n_embd;
            f.dspark_target_layers = s->dspark->model->target_layers;
            f.dspark_n_taps = n_taps;
        }
        if (cov_gdn) {
            f.gdn_in_state = (off == 0) ? s->gdn : e->gdn_verify;
            f.gdn_verify = e->gdn_verify;
            f.gdn_log = e->gdn_log;
            f.gdn_log_t0 = off;
            f.gdn_log_cap = e->gdn_log_cap;
        }
        if (s->mtp_on && m->mtp.kind == XELLM_MTP_QWEN4EXP_NEXTN) {
            f.mtp_h_out = s->mtp_h_buf + (size_t)s->mtp_h_n * xellm_mtp_h_dim(m);
        }
        if (run_chunk(&f, tokens + off, NULL, logits ? logits + (size_t)off * c->n_vocab : NULL) != 0) return -3;
        if (s->mtp_on) {
            const int E = c->n_embd;
            if (m->mtp.kind == XELLM_MTP_QWEN4EXP_NEXTN) {
                /* f.mtp_h_out already captured res_hc into s->mtp_h_buf */
            } else if (logits != NULL) {
                memcpy(s->mtp_h_buf + (size_t)s->mtp_h_n * E, e->hlast, sizeof(float) * (size_t)cn * E);
            } else {
                for (int t = 0; t < cn; t++)
                    ops_rmsnorm(e->act_x + (size_t)t * E, m->out_norm, s->mtp_h_buf + (size_t)(s->mtp_h_n + t) * E, E, c->eps);
            }
            s->mtp_h_n += cn;
        }
        for (int i = 0; i < cn; i++)
            s->prefix_hash[s->pos + i + 1] = (s->prefix_hash[s->pos + i] ^ (uint64_t)(tokens[off + i] + 1)) * FNV_PRIME;
        s->pos += cn;
    }
    if (cov_gdn) {
        s->gdn_verify_pending = 1;
        s->gdn_verify_pos0 = pos_before;
        s->gdn_verify_n = n;
        e->gdn_verify_owner = s;
    }
    if (e->prof_on && (s->mtp_on || s->dspark)) {
        e->mtp_prof.verify += xellm_prof_now() - mtp_t;
        e->mtp_prof.verify_head += e->prof[0].head + e->prof[1].head - mtp_head;
        if (n <= 16) e->mtp_prof.verify_batch[n]++;
    }
    return 0;
}


int xellm_forward_spec(xellm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps) {
    xellm_engine *e = s ? s->engine : NULL;
    double start = e && e->prof_on ? xellm_prof_now() : 0;
    if (e) pool_enter(e->pool);
    int rc = xellm_forward_spec_impl(s, tokens, n, logits, conv_snaps);
    if (e) pool_leave(e->pool);
    if (e && e->prof_on) e->mtp_prof.verify_wall += xellm_prof_now() - start;
    return rc;
}

