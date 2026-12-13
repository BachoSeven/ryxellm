#define _GNU_SOURCE
#include "engine_int.h"
#include "arch_profile.h"
#include "dspark.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline double prof_now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9;
}

#define MAXK 32768
#define FNV_BASIS 0xcbf29ce484222325ull
#define FNV_PRIME 0x100000001b3ull

static void *xalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64)) return NULL;
    return p;
}
static int imax(int a, int b) { return a > b ? a : b; }

static void refresh_kernel_desc(lfm_engine *e) {
    if (!e) return;
    if (e->fp16) snprintf(e->kernel_desc, sizeof e->kernel_desc, "fp16");
    else if (lfm_engine_gpu_active(e)) snprintf(e->kernel_desc, sizeof e->kernel_desc, "%s+xmx%s",
                                                e->kernel, e->act_f32 ? "-f32a" : (e->act_f16 ? "-f16a" : ""));
    else snprintf(e->kernel_desc, sizeof e->kernel_desc, "%s", e->kernel);
}

static void free_scratch_buffers(float *x, int x_gpu, block_q8 *qa, int qa_gpu,
                                 void *ha, int ha_gpu, void *hb, int hb_gpu,
                                 float *b[4], int b_gpu[4], float *fa, int fa_gpu, float *hlast, int hlast_gpu, void *hq, int hq_gpu) {
    lfm_gpu_free_host(x, x_gpu);
    lfm_gpu_free_host(qa, qa_gpu);
    if (ha) lfm_gpu_free_host(ha, ha_gpu);
    if (hb) lfm_gpu_free_host(hb, hb_gpu);
    for (int i = 0; i < 4; i++) lfm_gpu_free_host(b[i], b_gpu[i]);
    lfm_gpu_free_host(fa, fa_gpu);
    lfm_gpu_free_host(hlast, hlast_gpu); lfm_gpu_free_host(hq, hq_gpu);
}

static size_t ink_buf_per_tok(const lfm_config *c) {
    if (c->arch != ARCH_INKLING2 && c->arch != ARCH_INKLING2_LOOP) return 0;
    const int E = c->n_embd;
    const int n_phys = c->n_phys_layer > 0 ? c->n_phys_layer : c->n_layer;
    const int blk_sz = c->attn_res_block_size > 0 ? c->attn_res_block_size : 6;
    const int max_blocks = (n_phys + blk_sz - 1) / blk_sz + 2;
    const int n_ext = c->n_rel_extent > 0 ? c->n_rel_extent : 1024;
    const int hd = c->n_head * c->head_dim;
    const int kvd = c->n_kv_head * c->head_dim;
    const int gf_sz = imax(2 * E, c->n_head + hd + 2 * kvd);
    const int nb_ff = c->n_ff_exp / QK;
    size_t floats = (size_t)3 * max_blocks * E + (size_t)10 * E + (size_t)gf_sz +
                    (size_t)c->n_head * n_ext + (size_t)c->n_expert +
                    (size_t)c->n_expert_used * 2 +
                    (size_t)c->n_expert_used * c->n_ff_exp +
                    (size_t)c->n_expert_used * nb_ff * ((sizeof(block_q8) + 3) / 4) +
                    (size_t)E + (size_t)c->loop_gate_rank + 64;
    return floats * sizeof(float);
}

static size_t q4_buf_per_tok(const lfm_engine *e) {
    const lfm_config *c = &e->m->cfg;
    if (c->arch != ARCH_QWEN4EXP) return 0;
    const int E = c->n_embd;
    const int hc = c->hc_count > 0 ? c->hc_count : 1;
    const int hc_dim = hc * E;
    const size_t ws_hc  = (size_t)2 * hc_dim + (size_t)c->hc_low_rank + (size_t)hc;
    const size_t ws_ple = (size_t)c->ple_n_heads * c->ple_dim + (size_t)4 * hc_dim + (size_t)E;
    const size_t ws_qsa = (size_t)c->indexer_n_head * c->indexer_head_dim + (size_t)c->indexer_head_dim;
    const size_t ws_moe = (size_t)c->n_expert + (size_t)c->n_expert_used * 2 + (size_t)2 * c->n_ff_shared + (size_t)E
                        + (size_t)c->n_expert_used * (size_t)(c->n_ff_exp / QK + 1) * ((sizeof(block_q8) + 3) / 4)
                        + (e->fp16 ? (size_t)c->n_expert_used * c->n_ff_exp : 0);
    size_t ws_max = ws_hc;
    if (ws_ple > ws_max) ws_max = ws_ple;
    if (ws_qsa > ws_max) ws_max = ws_qsa;
    if (ws_moe > ws_max) ws_max = ws_moe;
    return ((size_t)hc_dim + (size_t)2 * E + (size_t)hc + ws_max) * sizeof(float);
}

static size_t engine_scratch_per_tok(const lfm_engine *e) {
    const int E = e->m->cfg.n_embd;
    size_t s = sizeof(float) * (size_t)E + sizeof(block_q8) * (size_t)e->qstride +
               4 * sizeof(float) * (size_t)e->maxout + sizeof(float) * (size_t)e->maxk +
               sizeof(float) * (size_t)E + e->hq_row + ink_buf_per_tok(&e->m->cfg) +
               q4_buf_per_tok(e);
    if (e->gpu) s += 2 * sizeof(uint16_t) * (size_t)e->maxk;
    if (e->m->had_block) s += sizeof(float) * (size_t)e->maxk;
    return s ? s : 1;
}

static int engine_max_pow2_batch(const lfm_engine *e) {
    size_t avail = lfm_mem_available_bytes();
    if (avail == 0) return 512;
    size_t per_tok = engine_scratch_per_tok(e);
    size_t held = (size_t)e->B * per_tok;
    size_t budget = (avail + held) / 8;
    size_t max_tok = budget / per_tok;
    if (max_tok < 1) return 1;
    int p = 1;
    while ((size_t)p <= max_tok / 2 && p <= (1 << 14)) p <<= 1;
    if (e->gpu && e->gpu_mode > 0 && e->m) {
        const lfm_arch_profile *prof = lfm_arch_profile_for(e->m);
        if (prof->gpu_batch_cap > 0 && p > prof->gpu_batch_cap) {
            p = prof->gpu_batch_cap;
        }
    }
    return p;
}

static int engine_alloc_scratch(lfm_engine *e, int batch) {
    const int E = e->m->cfg.n_embd;
    int nx_gpu = 0, nqa_gpu = 0, nha_gpu = 0, nhb_gpu = 0, nfa_gpu = 0, nhlast_gpu = 0, nhq_gpu = 0, nb_gpu[4] = { 0 };
    float *nx = NULL, *nb[4] = { NULL }, *nfa = NULL, *nhlast = NULL;
    block_q8 *nqa = NULL;
    void *nha = NULL, *nhb = NULL, *nhq = NULL;
    if (e->gpu) {
        nx  = lfm_gpu_alloc_host(sizeof(float) * (size_t)batch * E, 4096, &nx_gpu);
        nqa = lfm_gpu_alloc_host(sizeof(block_q8) * (size_t)batch * e->qstride, 4096, &nqa_gpu);
        nha = lfm_gpu_alloc_host(sizeof(uint16_t) * (size_t)batch * e->maxk, 4096, &nha_gpu);
        nhb = lfm_gpu_alloc_host(sizeof(uint16_t) * (size_t)batch * e->maxk, 4096, &nhb_gpu);
        nfa = lfm_gpu_alloc_host(sizeof(float) * (size_t)batch * e->maxk, 4096, &nfa_gpu);
        for (int i = 0; i < 4; i++)
            nb[i] = lfm_gpu_alloc_host(sizeof(float) * (size_t)batch * e->maxout, 4096, &nb_gpu[i]);
    } else {
        nx  = xalloc(sizeof(float) * (size_t)batch * E);
        nqa = xalloc(sizeof(block_q8) * (size_t)batch * e->qstride);
        nfa = xalloc(sizeof(float) * (size_t)batch * e->maxk);
        for (int i = 0; i < 4; i++) nb[i] = xalloc(sizeof(float) * (size_t)batch * e->maxout);
    }
    int max_h = batch > 16 ? batch : 16;
    int nhad_gpu = 0;
    float *nhad = e->m->had_block
                      ? (e->gpu ? lfm_gpu_alloc_host(sizeof(float) * (size_t)max_h * e->maxk, 4096, &nhad_gpu)
                                : xalloc(sizeof(float) * (size_t)max_h * e->maxk))
                      : NULL;
    if (e->gpu) {
        nhlast = lfm_gpu_alloc_host(sizeof(float) * (size_t)max_h * E, 4096, &nhlast_gpu);
        nhq = lfm_gpu_alloc_host(e->hq_row * (size_t)max_h, 4096, &nhq_gpu);
    } else {
        nhlast = xalloc(sizeof(float) * (size_t)max_h * E);
        nhq = xalloc(e->hq_row * (size_t)max_h);
    }
    size_t ink_pt = ink_buf_per_tok(&e->m->cfg);
    size_t ink_sz = ink_pt * (size_t)batch;
    int nink_gpu = 0;
    float *nink = ink_sz > 0 ? (e->gpu ? lfm_gpu_alloc_host(ink_sz, 4096, &nink_gpu) : xalloc(ink_sz)) : NULL;
    if (!nx || !nqa || (e->gpu && (!nha || !nhb)) || !nb[0] || !nb[1] || !nb[2] || !nb[3] ||
        !nfa || !nhlast || !nhq || (e->m->had_block && !nhad) || (ink_sz > 0 && !nink)) {
        lfm_gpu_free_host(nhad, nhad_gpu);
        lfm_gpu_free_host(nink, nink_gpu);
        free_scratch_buffers(nx, nx_gpu, nqa, nqa_gpu, nha, nha_gpu, nhb, nhb_gpu,
                             nb, nb_gpu, nfa, nfa_gpu, nhlast, nhlast_gpu, nhq, nhq_gpu);
        return -1;
    }
    if (e->gpu) lfm_gpu_sync(e->gpu);
    lfm_gpu_free_host(e->had, e->had_is_gpu); e->had = nhad; e->had_is_gpu = nhad_gpu;
    lfm_gpu_free_host(e->ink_buf, e->ink_is_gpu);
    free_scratch_buffers(e->x, e->x_is_gpu, e->qa, e->qa_is_gpu, e->ha, e->ha_is_gpu,
                         e->hb, e->hb_is_gpu, e->b, e->b_is_gpu, e->fa, e->fa_is_gpu, e->hlast, e->hlast_is_gpu, e->hq, e->hq_is_gpu);
    e->ink_buf = nink; e->ink_buf_bytes = ink_sz; e->ink_is_gpu = nink_gpu;
    e->x = nx; e->x_is_gpu = nx_gpu;
    e->qa = nqa; e->qa_is_gpu = nqa_gpu;
    e->ha = nha; e->ha_is_gpu = nha_gpu;
    e->hb = nhb; e->hb_is_gpu = nhb_gpu;
    for (int i = 0; i < 4; i++) { e->b[i] = nb[i]; e->b_is_gpu[i] = nb_gpu[i]; }
    e->fa = nfa; e->fa_is_gpu = nfa_gpu; e->hlast = nhlast; e->hq = nhq;
    e->hlast_is_gpu = nhlast_gpu; e->hq_is_gpu = nhq_gpu;
    e->B = batch;
    return 0;
}


static void engine_ensure_batch(lfm_engine *e, int need) {
    if (!e->B_auto || need <= e->B) return;
    int cap = engine_max_pow2_batch(e);
    e->B_cap = cap;
    if (e->B >= cap) return;
    int target = 1;
    while (target < need && target < cap) target <<= 1;
    while (target > e->B) {
        if (engine_alloc_scratch(e, target) == 0) return;
        target >>= 1;
    }
}

static int default_act_f16_for_model(const lfm_model *m) {
    const char *q8_env = getenv("LFMX_ACT_Q8");
    if (q8_env && *q8_env) return *q8_env == '0' ? 1 : 0;
    const char *env = getenv("LFMX_ACT_F16");
    if (env && *env) return *env != '0' ? 1 : 0;
    return lfm_arch_profile_for(m)->default_act_f16;
}

static int default_gpu_min_n(const lfm_model *m) {
    const char *s = getenv("LFMX_GPU_MIN_N");
    if (s && *s) {
        int v = atoi(s);
        if (v >= 1) return v;
    }
    const lfm_arch_profile *prof = lfm_arch_profile_for(m);
    if (m && prof->gpu_min_n_repacked > 0 &&
        m->exp_rp_is_gpu && m->repack_exps_mode != LFM_REPACK_EXPS_OFF) {
        return prof->gpu_min_n_repacked;
    }
    return prof->gpu_min_n > 0 ? prof->gpu_min_n : lfm_gpu_min_n();
}

lfm_engine_cfg lfm_engine_cfg_default(void) {
    return (lfm_engine_cfg){
        .nthreads = 0,
        .max_batch = 0,
        .pin = 1,
        .fp16 = 0,
        .act_f16 = -1,
        .act_f32 = -1,
        .kv_f16 = -1,
        .gpu_mode = -1,
        .gpu_min_n = 0,
        .gpu_head = 0,
        .profile = 0,
        .cpu_list = NULL,
    };
}

lfm_engine *lfm_engine_create(const lfm_model *m, const lfm_engine_cfg *cfg) {
    if (!m) return NULL;
    lfm_engine_cfg def;
    if (!cfg) { def = lfm_engine_cfg_default(); cfg = &def; }
    const lfm_config *c = &m->cfg;
    const int E = c->n_embd, HD = c->n_head * c->head_dim, FF = c->n_ff;
    const int is_ink = (c->arch == ARCH_INKLING2 || c->arch == ARCH_INKLING2_LOOP);
    int has_conv = is_ink;
    for (int l = 0; l < c->n_layer; l++) if (c->kind[l] == L_CONV || c->kind[l] == L_GDN) { has_conv = 1; break; }
    if (E > MAXK || HD > MAXK || FF > MAXK || c->n_ff_exp > MAXK || c->ssm_d_inner > MAXK || c->head_dim > LFM_MAX_HEAD_DIM || c->head_dim % QK ||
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
    lfm_engine *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->m = m; e->nt = nthreads;
    const char *mtp_fused_env = getenv("LFMX_MTP_FUSED_FFN");
    e->mtp_fused_ffn = !mtp_fused_env || strcmp(mtp_fused_env, "0") != 0;
    e->fp16 = (cfg->fp16 != 0);
    e->act_f16 = (cfg->act_f16 < 0) ? default_act_f16_for_model(m) : (cfg->act_f16 != 0);
    if (cfg->act_f32 < 0) {
        const char *act_f32_env = getenv("LFMX_ACT_F32");
        e->act_f32 = (act_f32_env && *act_f32_env == '1') ? 1 : 0;
    } else {
        e->act_f32 = (cfg->act_f32 != 0);
    }
    if (cfg->kv_f16 < 0) { e->kv_f16 = 1; e->kv_f16_set = 0; }
    else { e->kv_f16 = (cfg->kv_f16 != 0); e->kv_f16_set = 1; }
    e->gpu_mode = (cfg->gpu_mode < 0) ? lfm_gpu_env_mode() : cfg->gpu_mode;
    e->gpu_min_n = (cfg->gpu_min_n > 0) ? cfg->gpu_min_n : default_gpu_min_n(m);
    e->gpu_head = (cfg->gpu_head != 0);
    e->prof_on = (cfg->profile != 0);
    {
        const char *gpu_f16_env = getenv("LFMX_GPU_F16");
        int is_q4_0_model = (c->n_layer > 0);
        for (int l = 0; l < c->n_layer && is_q4_0_model; l++) {
            const lfm_layer *L0 = &m->layer[l];
            if ((L0->ffn_gate.w && L0->ffn_gate.type != GT_Q4_0) ||
                (L0->ffn_up.w   && L0->ffn_up.type   != GT_Q4_0) ||
                (L0->ffn_down.w && L0->ffn_down.type != GT_Q4_0)) {
                is_q4_0_model = 0;
            }
        }
        e->gpu_f16_ok = is_q4_0_model ? (gpu_f16_env && *gpu_f16_env == '1')
                                      : (!gpu_f16_env || *gpu_f16_env != '0');
        const char *ev_env = getenv("LFMX_GPU_EVENTS");
        e->gpu_events = (ev_env && *ev_env == '1') ? 1 : 0;
    }
    if (m->repack_is_gpu && lfm_gpu_available() && (!m->had_block || (m->had_block <= 4096 && m->had_sign_is_gpu))) e->gpu = lfm_gpu_new();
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
        if (ok != 0) { lfm_engine_free(e); return NULL; }
    } else {
        e->B_auto = 0;
        e->B_cap = max_batch;
        if (engine_alloc_scratch(e, max_batch) != 0) { lfm_engine_free(e); return NULL; }
    }
    e->tmp = xalloc(sizeof(float) * (size_t)nthreads * E);
    e->inv_freq = xalloc(sizeof(double) * (size_t)(c->head_dim / 2));
    e->inv_freq_swa = xalloc(sizeof(double) * (size_t)(c->head_dim / 2));
    if (e->gpu) {
        size_t if_sz = sizeof(float) * (size_t)(c->head_dim / 2);
        e->inv_freq_f32 = lfm_gpu_alloc_host(if_sz, 64, &e->inv_freq_is_gpu);
        e->inv_freq_swa_f32 = lfm_gpu_alloc_host(if_sz, 64, &e->inv_freq_is_gpu);
    }
    if (!e->tmp || !e->inv_freq || !e->inv_freq_swa) {
        lfm_engine_free(e); return NULL;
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
    if (!e->pool) { lfm_engine_free(e); return NULL; }
    return e;
}

lfm_engine *lfm_engine_new_ex(const lfm_model *m, int nthreads, int max_batch, int pin, const char *cpu_list) {
    lfm_engine_cfg cfg = lfm_engine_cfg_default();
    cfg.nthreads = nthreads;
    cfg.max_batch = max_batch;
    cfg.pin = pin;
    cfg.cpu_list = cpu_list;
    return lfm_engine_create(m, &cfg);
}

lfm_engine *lfm_engine_new(const lfm_model *m, int nthreads, int max_batch, int pin) {
    return lfm_engine_new_ex(m, nthreads, max_batch, pin, NULL);
}

void lfm_engine_free(lfm_engine *e) {
    if (!e) return;
    if (e->pool) pool_destroy(e->pool);
    free_scratch_buffers(e->x, e->x_is_gpu, e->qa, e->qa_is_gpu, e->ha, e->ha_is_gpu,
                         e->hb, e->hb_is_gpu, e->b, e->b_is_gpu, e->fa, e->fa_is_gpu, e->hlast, e->hlast_is_gpu, e->hq, e->hq_is_gpu);
    lfm_gpu_free_host(e->head_logits, e->head_logits_is_gpu);
    if (e->gpu) lfm_gpu_free(e->gpu);
    lfm_gpu_free_host(e->inv_freq_f32, e->inv_freq_is_gpu);
    lfm_gpu_free_host(e->inv_freq_swa_f32, e->inv_freq_is_gpu);
    lfm_gpu_free_host(e->ink_buf, e->ink_is_gpu);
    lfm_gpu_free_host(e->q4_buf, e->q4_buf_is_gpu);
    lfm_gpu_free_host(e->moe_stage, e->moe_stage_is_gpu);
    lfm_gpu_free_host(e->gdn_verify, e->gdn_verify_is_gpu);
    free(e->gdn_log);
    lfm_gpu_free_host(e->had, e->had_is_gpu); free(e->tmp); free(e->inv_freq); free(e->inv_freq_swa); free(e);
}
int lfm_engine_gpu_active(const lfm_engine *e) {
    return e && !e->fp16 && e->gpu && e->gpu_mode > 0 && e->m->repack_is_gpu && e->qa_is_gpu &&
           e->b_is_gpu[0] && e->b_is_gpu[1] && e->b_is_gpu[2] && e->b_is_gpu[3];
}
const char *lfm_engine_kernel(const lfm_engine *e) { return e ? e->kernel_desc : ""; }
int lfm_engine_threads(const lfm_engine *e) { return e->nt; }
int lfm_engine_batch(const lfm_engine *e) { return e ? e->B : 0; }
int lfm_engine_max_batch(const lfm_engine *e) { return e ? e->B_cap : 0; }
void lfm_engine_set_fp16(lfm_engine *e, int fp16) {
    if (!e) return;
    e->fp16 = (fp16 != 0);
    refresh_kernel_desc(e);
}
void lfm_engine_set_act_f16(lfm_engine *e, int act_f16) {
    if (!e) return;
    if (act_f16 < 0) {
        e->act_f16 = default_act_f16_for_model(e->m);
    } else {
        e->act_f16 = act_f16 != 0;
    }
    refresh_kernel_desc(e);
}
void lfm_engine_set_act_f32(lfm_engine *e, int act_f32) {
    if (!e) return;
    if (act_f32 < 0) {
        const char *env = getenv("LFMX_ACT_F32");
        e->act_f32 = (env && *env == '1') ? 1 : 0;
    } else {
        e->act_f32 = act_f32 != 0;
    }
    refresh_kernel_desc(e);
}
void lfm_engine_set_gpu(lfm_engine *e, int mode) {
    if (!e) return;
    e->gpu_mode = mode < 0 ? lfm_gpu_env_mode() : mode;
    refresh_kernel_desc(e);
}
void lfm_engine_set_gpu_min_n(lfm_engine *e, int n) {
    if (e) e->gpu_min_n = n > 0 ? n : default_gpu_min_n(e->m);
}
void lfm_engine_set_gpu_head(lfm_engine *e, int enable) {
    if (e) e->gpu_head = enable != 0;
}
void lfm_engine_set_kv_f16(lfm_engine *e, int kv_f16) {
    if (!e) return;
    if (kv_f16 < 0) { e->kv_f16 = 1; e->kv_f16_set = 0; }
    else { e->kv_f16 = kv_f16 != 0; e->kv_f16_set = 1; }
}
void lfm_engine_set_profile(lfm_engine *e, int enable) { if (e) e->prof_on = enable != 0; }
void lfm_engine_reset_profile(lfm_engine *e) { if (e) { memset(e->prof, 0, sizeof e->prof); memset(e->q4_prof, 0, sizeof e->q4_prof); memset(&e->mtp_prof, 0, sizeof e->mtp_prof); memset(e->ffn_prof, 0, sizeof e->ffn_prof); memset(&e->ink_moe_prof, 0, sizeof e->ink_moe_prof); } }
void lfm_engine_print_profile(const lfm_engine *e, FILE *out) {
    if (!e || !out) return;
    fprintf(out, "  mtp phases ms: draft=%.3f verify=%.3f rollback=%.3f accept=%.3f fallback=%.3f\n",
            e->mtp_prof.draft_wall*1000, e->mtp_prof.verify_wall*1000, e->mtp_prof.rollback_wall*1000,
            e->mtp_prof.accept_wall*1000, e->mtp_prof.forward_wall*1000);
    fprintf(out, "  mtp nested ms: nextn_trunk=%.3f nextn_head=%.3f selection=%.3f replay=%.3f commit=%.3f replay_calls=%d replay_tokens=%d\n",
            (e->mtp_prof.qwen_total-e->mtp_prof.qwen_head)*1000, e->mtp_prof.qwen_head*1000,
            e->mtp_prof.selection*1000, e->mtp_prof.replay*1000, e->mtp_prof.commit*1000, e->mtp_prof.replay_calls, e->mtp_prof.replay_tokens);
    fprintf(out, "  nextn batch sizes:");
    for (int i=1;i<=16;i++) if(e->mtp_prof.qwen_batch[i]) fprintf(out," %d:%d",i,e->mtp_prof.qwen_batch[i]);
    fprintf(out,"\n");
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
        fprintf(out, "    verify batch sizes:");
        for (int i = 1; i <= 16; i++) if (e->mtp_prof.verify_batch[i]) fprintf(out, " %d:%d", i, e->mtp_prof.verify_batch[i]);
        fprintf(out, "\n    timings are wall time; assistant includes pre-projection and layers; verify trunk includes bookkeeping.\n");
    }
    if (e->mtp_prof.dspark_rounds > 0) {
        double inv_r = 1000.0 / e->mtp_prof.dspark_rounds;
        fprintf(out, "  dspark rounds=%d  ingest=%.2f ms (%.2f/rnd)  backbone=%.2f ms (%.2f/rnd)  head=%.2f ms (%.2f/rnd)  markov=%.2f ms (%.2f/rnd)\n",
                e->mtp_prof.dspark_rounds,
                e->mtp_prof.dspark_ingest * 1000.0, e->mtp_prof.dspark_ingest * inv_r,
                e->mtp_prof.dspark_backbone * 1000.0, e->mtp_prof.dspark_backbone * inv_r,
                e->mtp_prof.dspark_head * 1000.0, e->mtp_prof.dspark_head * inv_r,
                e->mtp_prof.dspark_markov * 1000.0, e->mtp_prof.dspark_markov * inv_r);
        fprintf(out, "    verify batch sizes:");
        for (int i = 1; i <= 16; i++) if (e->mtp_prof.verify_batch[i]) fprintf(out, " %d:%d", i, e->mtp_prof.verify_batch[i]);
        fprintf(out, "\n");
    }
    for (int m = 1; m >= 0; m--) {
        if (!e->prof[m].calls) continue;
        const double inv = 1000.0 / e->prof[m].calls;
        const double tot = (e->prof[m].embed + e->prof[m].norm_q + e->prof[m].mm_conv + e->prof[m].conv +
                            e->prof[m].mm_attn + e->prof[m].qk_prep + e->prof[m].attn_swa + e->prof[m].attn_glob +
                            e->prof[m].mm_ffn + e->prof[m].silu_q + e->prof[m].postnorm + e->prof[m].head) * inv;
        fprintf(out, "  profile %s (%d calls, %d toks, %.2f ms/call):\n",
                m ? "pp" : "tg", e->prof[m].calls, e->prof[m].toks, tot);
        fprintf(out, "    mm_ffn=%6.2f ms (%4.1f%%)  mm_conv=%5.2f ms (%4.1f%%)  mm_attn=%5.2f ms (%4.1f%%)  head=%5.2f ms (%4.1f%%)\n",
                e->prof[m].mm_ffn * inv, 100.0 * e->prof[m].mm_ffn * inv / tot,
                e->prof[m].mm_conv * inv, 100.0 * e->prof[m].mm_conv * inv / tot,
                e->prof[m].mm_attn * inv, 100.0 * e->prof[m].mm_attn * inv / tot,
                e->prof[m].head * inv, 100.0 * e->prof[m].head * inv / tot);
        fprintf(out, "    attn_g=%6.2f ms (%4.1f%%)  attn_sw=%5.2f ms (%4.1f%%)  conv=%5.2f ms  qk=%5.2f ms  down=%5.2f ms  norm=%5.2f ms\n",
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
        fprintf(out, "  profile q4 %s (%d calls, %d toks, %.2f ms/call):\n",
                m ? "pp" : "tg", e->q4_prof[m].calls, e->q4_prof[m].toks, tot);
        fprintf(out, "    hc=%6.2f ms (%4.1f%%)  ple=%5.2f ms (%4.1f%%)  gdn=%5.2f ms (%4.1f%%)  qsa=%5.2f ms (%4.1f%%)\n",
                e->q4_prof[m].hc * inv, 100.0 * e->q4_prof[m].hc * inv / tot,
                e->q4_prof[m].ple * inv, 100.0 * e->q4_prof[m].ple * inv / tot,
                e->q4_prof[m].gdn * inv, 100.0 * e->q4_prof[m].gdn * inv / tot,
                e->q4_prof[m].qsa * inv, 100.0 * e->q4_prof[m].qsa * inv / tot);
        fprintf(out, "    moe_route=%5.2f ms (%4.1f%%)  moe_exps=%6.2f ms (%4.1f%%)  shexp=%5.2f ms (%4.1f%%)  head=%5.2f ms (%4.1f%%)\n",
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

/* ---------- sessions ---------- */
static int ink_sconv_stride(const lfm_config *c) {
    int max_kvd = c->n_kv_head * c->head_dim;
    for (int l = 0; l < c->n_layer; l++) {
        int kvd = lfm_layer_kv_head(c, l) * lfm_layer_head_dim(c, l);
        if (kvd > max_kvd) max_kvd = kvd;
    }
    return 2 * max_kvd + 2 * c->n_embd;
}
static size_t conv_state_bytes(const lfm_session *s) {
    const lfm_config *c = &s->e->m->cfg;
    if (c->conv_k <= 1) return 0;
    if (c->arch == ARCH_INKLING2 || c->arch == ARCH_INKLING2_LOOP)
        return (size_t)c->n_layer * (size_t)(c->conv_k - 1) * (size_t)ink_sconv_stride(c) * sizeof(float);
    if (s->n_conv <= 0) return 0;
    return (size_t)s->n_conv * (size_t)(c->conv_k - 1) * (size_t)c->n_embd * sizeof(float);
}
static size_t gdn_conv_bytes(const lfm_session *s) {
    const lfm_config *c = &s->e->m->cfg;
    if (s->n_gdn <= 0 || c->conv_k <= 1) return 0;
    return (size_t)s->n_gdn * (size_t)(c->conv_k - 1) * (size_t)c->ssm_conv_channels * sizeof(float);
}
static size_t gdn_mat_bytes(const lfm_session *s) {
    const lfm_config *c = &s->e->m->cfg;
    if (s->n_gdn <= 0) return 0;
    return (size_t)s->n_gdn * (size_t)c->ssm_dt_rank * (size_t)c->ssm_d_state * (size_t)c->ssm_d_state * sizeof(float);
}
static size_t ple_conv_bytes(const lfm_session *s) {
    const lfm_config *c = &s->e->m->cfg;
    if (c->arch != ARCH_QWEN4EXP || c->ple_layer < 0 || c->ple_conv_k <= 1) return 0;
    size_t hist = (size_t)(c->ple_conv_k - 1) * (size_t)c->ple_ngram_size;
    return hist * (size_t)c->hc_count * (size_t)c->n_embd * sizeof(float);
}
static int engine_want_kv_eb(const lfm_engine *e) {
    int f16 = e->kv_f16 && (!e->fp16 || e->kv_f16_set);
    return f16 ? 2 : 4;
}

static inline int mtp_is_nextn(const lfm_model *m) {
    return m && (m->mtp.kind == LFM_MTP_QWEN35_NEXTN || m->mtp.kind == LFM_MTP_QWEN4EXP_NEXTN);
}

static inline int mtp_h_dim(const lfm_model *m) {
    if (!m) return 0;
    return m->mtp.kind == LFM_MTP_QWEN4EXP_NEXTN ? (m->cfg.hc_count * m->cfg.n_embd) : m->cfg.n_embd;
}

static int mtp_reserve_kv(lfm_session *s, int need) {
    const lfm_model *m = s->e->m;
    const lfm_mtp *mtp = &m->mtp;
    if (!mtp_is_nextn(m)) return 0;
    const int eb = s->kv_eb ? s->kv_eb : engine_want_kv_eb(s->e);
    const int need_idx = (mtp->kind == LFM_MTP_QWEN4EXP_NEXTN && m->cfg.indexer_kpool > 0);
    if (need <= s->mtp_cap && s->mtp_kc && s->mtp_vc && eb == s->kv_eb &&
        (!need_idx || (s->mtp_idx_k_raw && s->mtp_idx_k_pool)))
        return 0;
    int ncap = s->mtp_cap ? s->mtp_cap : 256;
    while (ncap < need) ncap = ncap < s->ctx / 2 ? ncap * 2 : s->ctx;
    if (ncap > s->ctx) ncap = s->ctx;
    const size_t kvd = (size_t)mtp->kv_head[0] * (size_t)mtp->head_dim[0];
    const size_t new_sz = (size_t)ncap * kvd * (size_t)eb;
    if (s->e->gpu) {
        int nk_gpu = 0, nv_gpu = 0;
        void *nk = lfm_gpu_alloc_host(new_sz, 4096, &nk_gpu);
        void *nv = lfm_gpu_alloc_host(new_sz, 4096, &nv_gpu);
        if (!nk || !nv) {
            lfm_gpu_free_host(nk, nk_gpu);
            lfm_gpu_free_host(nv, nv_gpu);
            return -1;
        }
        if (s->mtp_kc && s->mtp_cap > 0 && eb == s->kv_eb) {
            int copy_cnt = s->mtp_pos < ncap ? s->mtp_pos : ncap;
            if (copy_cnt > s->mtp_cap) copy_cnt = s->mtp_cap;
            memcpy(nk, s->mtp_kc, (size_t)copy_cnt * kvd * (size_t)eb);
            memcpy(nv, s->mtp_vc, (size_t)copy_cnt * kvd * (size_t)eb);
        }
        lfm_gpu_free_host(s->mtp_kc, s->mtp_kc_is_gpu);
        lfm_gpu_free_host(s->mtp_vc, s->mtp_vc_is_gpu);
        s->mtp_kc = nk; s->mtp_vc = nv;
        s->mtp_kc_is_gpu = nk_gpu; s->mtp_vc_is_gpu = nv_gpu;
    } else {
        void *nk = realloc(s->mtp_kc, new_sz);
        if (!nk) return -1;
        s->mtp_kc = nk;
        void *nv = realloc(s->mtp_vc, new_sz);
        if (!nv) return -1;
        s->mtp_vc = nv;
    }
    if (need_idx) {
        const size_t id = (size_t)m->cfg.indexer_head_dim;
        const size_t kp = (size_t)m->cfg.indexer_kpool;
        float *nr = realloc(s->mtp_idx_k_raw, (size_t)ncap * id * sizeof(float));
        if (!nr) return -1;
        s->mtp_idx_k_raw = nr;
        float *np = realloc(s->mtp_idx_k_pool, ((size_t)ncap / kp + 2) * id * sizeof(float));
        if (!np) return -1;
        s->mtp_idx_k_pool = np;
    }
    s->mtp_cap = ncap;
    return 0;
}


static void copy_kv_preserve(void *dst, int dst_cap, const void *src, int src_cap,
                             int pos, int win, size_t row_bytes) {
    if (pos <= 0 || src_cap <= 0 || dst_cap <= 0) return;
    if (win > 0 && pos > src_cap) {
        int cnt = pos < win ? pos : win;
        if (cnt > dst_cap) cnt = dst_cap;
        const uint8_t *sp = src;
        uint8_t *dp = dst;
        for (int q = pos - cnt; q < pos; q++)
            memcpy(dp + (size_t)(q % dst_cap) * row_bytes, sp + (size_t)(q % src_cap) * row_bytes, row_bytes);
        return;
    }
    int copy_cnt = pos < dst_cap ? pos : dst_cap;
    if (copy_cnt > src_cap) copy_cnt = src_cap;
    memcpy(dst, src, (size_t)copy_cnt * row_bytes);
}

static int session_reserve(lfm_session *s, int need) {
    const int want_eb = engine_want_kv_eb(s->e);
    const int eb_changed = (s->pos == 0 && s->kv_eb != want_eb);
    int swa_grow = 0;
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0) {
            int ring = s->win_a[a] + s->e->B;
            if (ring > s->ctx) ring = s->ctx;
            if (ring > s->cap_a[a]) { swa_grow = 1; break; }
        }
    }
    if (need <= s->cap && !eb_changed && !swa_grow) return 0;
    const lfm_config *c = &s->e->m->cfg;
    int ncap = s->cap ? s->cap : 256;
    while (ncap < need) ncap = ncap < s->ctx / 2 ? ncap * 2 : s->ctx;
    if (ncap > s->ctx) ncap = s->ctx;

    const int eb = eb_changed ? want_eb : (s->kv_eb ? s->kv_eb : want_eb);
    for (int a = 0; a < s->n_attn; a++) {
        const size_t kvd = s->kvd_a[a];
        int acap = ncap;
        if (s->win_a[a] > 0) {
            int ring = s->win_a[a] + s->e->B;
            if (ring > s->ctx) ring = s->ctx;
            acap = ring;
        }
        if (acap != s->cap_a[a] || eb != s->kv_eb || !s->kc[a] || !s->vc[a]) {
            const size_t row_bytes = kvd * (size_t)eb;
            size_t new_sz = (size_t)acap * row_bytes;
            const int old_cap_a = s->cap_a[a];
            if (s->e->gpu) {
                int nk_gpu = 0, nv_gpu = 0;
                void *nk = lfm_gpu_alloc_host(new_sz, 4096, &nk_gpu);
                void *nv = lfm_gpu_alloc_host(new_sz, 4096, &nv_gpu);
                if (!nk || !nv) {
                    lfm_gpu_free_host(nk, nk_gpu);
                    lfm_gpu_free_host(nv, nv_gpu);
                    return -1;
                }
                lfm_gpu_sync(s->e->gpu);
                if (s->kc[a] && s->cap_a[a] > 0 && eb == s->kv_eb) {
                    copy_kv_preserve(nk, acap, s->kc[a], s->cap_a[a], s->pos, s->win_a[a], row_bytes);
                    copy_kv_preserve(nv, acap, s->vc[a], s->cap_a[a], s->pos, s->win_a[a], row_bytes);
                }
                lfm_gpu_free_host(s->kc[a], s->kc_is_gpu ? s->kc_is_gpu[a] : 0);
                lfm_gpu_free_host(s->vc[a], s->vc_is_gpu ? s->vc_is_gpu[a] : 0);
                s->kc[a] = nk; s->vc[a] = nv;
                if (s->kc_is_gpu) s->kc_is_gpu[a] = nk_gpu;
                if (s->vc_is_gpu) s->vc_is_gpu[a] = nv_gpu;
                s->cap_a[a] = acap;
            } else if (s->win_a[a] > 0 && s->kc[a] && s->pos > s->cap_a[a] && eb == s->kv_eb) {
                void *nk = malloc(new_sz), *nv = malloc(new_sz);
                if (!nk || !nv) { free(nk); free(nv); return -1; }
                copy_kv_preserve(nk, acap, s->kc[a], s->cap_a[a], s->pos, s->win_a[a], row_bytes);
                copy_kv_preserve(nv, acap, s->vc[a], s->cap_a[a], s->pos, s->win_a[a], row_bytes);
                free(s->kc[a]); free(s->vc[a]);
                s->kc[a] = nk; s->vc[a] = nv;
                s->cap_a[a] = acap;
            } else {
                void *nk = realloc(s->kc[a], new_sz);
                if (!nk) return -1;
                s->kc[a] = nk;
                void *nv = realloc(s->vc[a], new_sz);
                if (!nv) return -1;
                s->vc[a] = nv;
                s->cap_a[a] = acap;
            }
            if (c->arch == ARCH_QWEN4EXP && c->indexer_kpool > 0) {
                const size_t kr_sz = (size_t)acap * (size_t)c->indexer_head_dim * sizeof(float);
                const size_t n_pools = (size_t)(acap / c->indexer_kpool + 1);
                const size_t kp_sz = n_pools * (size_t)c->indexer_head_dim * sizeof(float);
                if (s->e->gpu) {
                    int nkr_gpu = 0, nkp_gpu = 0;
                    float *nkr = lfm_gpu_alloc_host(kr_sz, 64, &nkr_gpu);
                    float *nkp = lfm_gpu_alloc_host(kp_sz, 64, &nkp_gpu);
                    if (!nkr || !nkp) {
                        lfm_gpu_free_host(nkr, nkr_gpu);
                        lfm_gpu_free_host(nkp, nkp_gpu);
                        return -1;
                    }
                    if (s->idx_k_raw[a] && old_cap_a > 0) {
                        size_t copy_kr = (size_t)old_cap_a * (size_t)c->indexer_head_dim * sizeof(float);
                        if (copy_kr > kr_sz) copy_kr = kr_sz;
                        memcpy(nkr, s->idx_k_raw[a], copy_kr);
                    }
                    if (s->idx_k_pool[a] && old_cap_a > 0) {
                        size_t old_pools = (size_t)(old_cap_a / c->indexer_kpool + 1);
                        size_t copy_kp = old_pools * (size_t)c->indexer_head_dim * sizeof(float);
                        if (copy_kp > kp_sz) copy_kp = kp_sz;
                        memcpy(nkp, s->idx_k_pool[a], copy_kp);
                    }
                    lfm_gpu_free_host(s->idx_k_raw[a], s->idx_k_raw_is_gpu ? s->idx_k_raw_is_gpu[a] : 0);
                    lfm_gpu_free_host(s->idx_k_pool[a], s->idx_k_pool_is_gpu ? s->idx_k_pool_is_gpu[a] : 0);
                    s->idx_k_raw[a] = nkr;
                    s->idx_k_pool[a] = nkp;
                    if (s->idx_k_raw_is_gpu)  s->idx_k_raw_is_gpu[a]  = nkr_gpu;
                    if (s->idx_k_pool_is_gpu) s->idx_k_pool_is_gpu[a] = nkp_gpu;
                } else {
                    float *nkr = realloc(s->idx_k_raw[a], kr_sz);
                    if (!nkr) return -1;
                    s->idx_k_raw[a] = nkr;
                    float *nkp = realloc(s->idx_k_pool[a], kp_sz);
                    if (!nkp) return -1;
                    s->idx_k_pool[a] = nkp;
                }
            }
        }
    }
    int mch = (ncap + LFM_KV_MIN_CHUNK - 1) / LFM_KV_MIN_CHUNK;
    if (mch < 1) mch = 1;
    if (mch > s->max_chunks || !s->attn_part) {
        size_t pbytes = (size_t)mch * c->n_head * (c->head_dim + 2) * sizeof(float);
        float *np = realloc(s->attn_part, pbytes ? pbytes : 64);
        if (!np) return -1;
        s->attn_part = np;
        s->max_chunks = mch;
    }
    if (ncap > s->cap || !s->ph) {
        uint64_t *nph = realloc(s->ph, ((size_t)ncap + 1) * sizeof(uint64_t));
        if (!nph) return -1;
        s->ph = nph;
        if (s->cap == 0) s->ph[0] = FNV_BASIS;
    }
    if (c->arch == ARCH_QWEN4EXP && c->ple_layer >= 0 && (ncap > s->cap || !s->tok_hist)) {
        int32_t *nth = realloc(s->tok_hist, (size_t)ncap * sizeof(int32_t));
        if (!nth) return -1;
        s->tok_hist = nth;
    }
    s->cap = ncap;
    s->kv_eb = eb;
    if (s->mtp_on && mtp_reserve_kv(s, ncap)) return -1;
    return 0;
}


lfm_session *lfm_session_new(lfm_engine *e, int ctx) {
    const lfm_config *c = &e->m->cfg;
    if (ctx == 0) ctx = c->n_ctx;
    if (ctx < 1 || ctx > (1 << 20)) return NULL;
    lfm_session *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->e = e; s->ctx = ctx;
    s->conv_idx = calloc((size_t)c->n_layer, sizeof(int));
    s->gdn_idx  = calloc((size_t)c->n_layer, sizeof(int));
    s->attn_idx = calloc((size_t)c->n_layer, sizeof(int));
    for (int l = 0; l < c->n_layer; l++) {
        if (c->kind[l] == L_CONV) s->conv_idx[l] = s->n_conv++;
        else if (c->kind[l] == L_GDN) s->gdn_idx[l] = s->n_gdn++;
        else s->attn_idx[l] = s->n_attn++;
    }
    size_t cbytes = conv_state_bytes(s);
    if (cbytes > 0) {
        if (e->gpu) {
            s->conv = lfm_gpu_alloc_host(cbytes, 4096, &s->conv_is_gpu);
            if (s->conv) memset(s->conv, 0, cbytes);
        } else {
            s->conv = calloc(1, cbytes);
        }
    }
    size_t gc_bytes = gdn_conv_bytes(s), gm_bytes = gdn_mat_bytes(s);
    if (gc_bytes + gm_bytes > 0) {
        if (e->gpu) {
            s->gdn_conv = lfm_gpu_alloc_host(gc_bytes, 4096, &s->gdn_is_gpu);
            s->gdn      = lfm_gpu_alloc_host(gm_bytes, 4096, &s->gdn_is_gpu);
            if (s->gdn_conv) memset(s->gdn_conv, 0, gc_bytes);
            if (s->gdn)      memset(s->gdn, 0, gm_bytes);
        } else {
            s->gdn_conv = calloc(1, gc_bytes);
            s->gdn      = calloc(1, gm_bytes);
        }
    }
    s->kc = calloc((size_t)s->n_attn, sizeof(void *));
    s->vc = calloc((size_t)s->n_attn, sizeof(void *));
    s->kc_is_gpu = calloc((size_t)s->n_attn, sizeof(int));
    s->vc_is_gpu = calloc((size_t)s->n_attn, sizeof(int));
    s->cap_a = calloc((size_t)s->n_attn, sizeof(int));
    s->win_a = calloc((size_t)s->n_attn, sizeof(int));
    s->kvd_a = calloc((size_t)s->n_attn, sizeof(size_t));
    if (c->arch == ARCH_QWEN4EXP && c->indexer_kpool > 0) {
        s->idx_k_raw         = calloc((size_t)s->n_attn, sizeof(float *));
        s->idx_k_pool        = calloc((size_t)s->n_attn, sizeof(float *));
        s->idx_k_raw_is_gpu  = calloc((size_t)s->n_attn, sizeof(int));
        s->idx_k_pool_is_gpu = calloc((size_t)s->n_attn, sizeof(int));
    }
    size_t pc_bytes = ple_conv_bytes(s);
    if (pc_bytes > 0) s->ple_conv = calloc(1, pc_bytes);
    if (s->win_a && s->kvd_a && s->attn_idx) {
        for (int l = 0; l < c->n_layer; l++) {
            if (c->kind[l] == L_ATTN) {
                int a = s->attn_idx[l];
                s->win_a[a] = c->window[l];
                s->kvd_a[a] = (size_t)lfm_layer_kv_head(c, l) * (size_t)lfm_layer_head_dim(c, l);
            }
        }
    }
    int init_cap = ctx < 256 ? ctx : 256;
    if (!s->conv_idx || !s->gdn_idx || !s->attn_idx || (cbytes > 0 && !s->conv) ||
        (gc_bytes > 0 && !s->gdn_conv) || (gm_bytes > 0 && !s->gdn) ||
        !s->kc || !s->vc || !s->kc_is_gpu || !s->vc_is_gpu || !s->cap_a || !s->win_a || !s->kvd_a ||
        session_reserve(s, init_cap)) {
        lfm_session_free(s); return NULL;
    }
    return s;
}
void lfm_session_free(lfm_session *s) {
    if (!s) return;
    if (s->e && s->e->gdn_verify_owner == s) s->e->gdn_verify_owner = NULL;
    for (int a = 0; s->kc && s->vc && a < s->n_attn; a++) {
        lfm_gpu_free_host(s->kc[a], s->kc_is_gpu ? s->kc_is_gpu[a] : 0);
        lfm_gpu_free_host(s->vc[a], s->vc_is_gpu ? s->vc_is_gpu[a] : 0);
        if (s->idx_k_raw)  lfm_gpu_free_host(s->idx_k_raw[a], s->idx_k_raw_is_gpu ? s->idx_k_raw_is_gpu[a] : 0);
        if (s->idx_k_pool) lfm_gpu_free_host(s->idx_k_pool[a], s->idx_k_pool_is_gpu ? s->idx_k_pool_is_gpu[a] : 0);
    }
    free(s->idx_k_raw); free(s->idx_k_pool);
    free(s->idx_k_raw_is_gpu); free(s->idx_k_pool_is_gpu);
    free(s->ple_conv); free(s->tok_hist);
    free(s->kc); free(s->vc); free(s->kc_is_gpu); free(s->vc_is_gpu);
    free(s->cap_a); free(s->win_a); free(s->kvd_a);
    lfm_gpu_free_host(s->conv, s->conv_is_gpu);
    lfm_gpu_free_host(s->conv_snaps_gpu, s->conv_snaps_gpu_is_gpu);
    lfm_gpu_free_host(s->gdn_conv, s->gdn_is_gpu);
    lfm_gpu_free_host(s->gdn, s->gdn_is_gpu);
    lfm_gpu_free_host(s->mtp_kc, s->mtp_kc_is_gpu);
    lfm_gpu_free_host(s->mtp_vc, s->mtp_vc_is_gpu);
    free(s->mtp_idx_k_raw);
    free(s->mtp_idx_k_pool);
    free(s->mtp_pending_h);
    free(s->mtp_h_buf);
    free(s->mtp_pend_toks);
    free(s->mtp_pend_h);
    free(s->mtp_logits);
    lfm_dspark_state_free(s->dspark);
    free(s->conv_idx); free(s->gdn_idx); free(s->attn_idx); free(s->attn_part); free(s->ph);
    free(s);
}
void lfm_session_reset(lfm_session *s) {
    size_t cbytes = conv_state_bytes(s), gc = gdn_conv_bytes(s), gm = gdn_mat_bytes(s);
    s->pos = 0; s->ph[0] = FNV_BASIS;
    s->image_width = s->image_height = s->image_start = 0;
    s->gdn_verify_pending = 0;
    if (s->e && s->e->gdn_verify_owner == s) s->e->gdn_verify_owner = NULL;
    s->mtp_pos = 0; s->mtp_has_pending = 0; s->mtp_h_n = 0; s->mtp_pend_n = 0;
    s->mtp_draft0_tok = -1; s->mtp_draft0_pos = -1;
    lfm_dspark_state_reset(s->dspark);
    s->dspark_tap_pos0 = 0;
    s->dspark_tap_n = 0;
    if (s->conv && cbytes > 0) memset(s->conv, 0, cbytes);
    if (s->gdn_conv && gc > 0) memset(s->gdn_conv, 0, gc);
    if (s->gdn && gm > 0)      memset(s->gdn, 0, gm);
    size_t pc = ple_conv_bytes(s);
    if (s->ple_conv && pc > 0) memset(s->ple_conv, 0, pc);
}
int lfm_session_pos(const lfm_session *s) { return s->pos; }
int lfm_session_ctx(const lfm_session *s) { return s->ctx; }
int lfm_session_batch(const lfm_session *s) {
    if (!s || !s->e) return 128;
    return s->e->B_auto ? s->e->B_cap : s->e->B;
}
size_t lfm_session_state_bytes(const lfm_session *s) {
    size_t kv_bytes = 0;
    for (int a = 0; a < s->n_attn; a++) kv_bytes += 2 * (size_t)s->cap_a[a] * s->kvd_a[a] * (size_t)s->kv_eb;
    if (s->mtp_kc && s->mtp_cap > 0 && s->e && mtp_is_nextn(s->e->m)) {
        size_t mkvd = (size_t)s->e->m->mtp.kv_head[0] * (size_t)s->e->m->mtp.head_dim[0];
        kv_bytes += 2 * (size_t)s->mtp_cap * mkvd * (size_t)s->kv_eb;
    }
    return conv_state_bytes(s) + gdn_conv_bytes(s) + gdn_mat_bytes(s) + ple_conv_bytes(s) + kv_bytes;
}

void lfm_session_set_abort(lfm_session *s, const volatile sig_atomic_t *abort_flag) {
    if (s) s->abort_flag = abort_flag;
}

void lfm_session_set_layer_cb(lfm_session *s, void (*cb)(void *user, int cur_layer, int n_layers), void *user) {
    if (!s) return;
    s->layer_cb = cb;
    s->layer_cb_user = user;
}

void lfm_session_set_trace(lfm_session *s, int trace_pos,
                           void (*cb)(void *user, int layer, const char *tag, const float *vec, int len),
                           void *user) {
    if (!s) return;
    s->trace_pos = trace_pos;
    s->trace_cb = cb;
    s->trace_user = user;
}

void lfm_session_set_moe_trace(lfm_session *s, lfm_moe_trace_fn cb, void *user) {
    if (!s) return;
    s->moe_trace_cb = cb;
    s->moe_trace_user = user;
}

static void trace_emit_f32(fw_t *f, int gpu_sync, int layer, const char *tag, const float *v, int len) {
    if (gpu_sync) lfm_gpu_sync(f->e->gpu);
    f->s->trace_cb(f->s->trace_user, layer, tag, v, len);
}

static void trace_emit_kv(fw_t *f, int gpu_sync, int layer, const char *tag, const void *buf, int slot, int n) {
    if (gpu_sync) lfm_gpu_sync(f->e->gpu);
    float *tmp = xalloc(sizeof(float) * (size_t)n);
    if (!tmp) return;
    if (f->s->kv_eb == 2) {
        const uint16_t *h = (const uint16_t *)buf + (size_t)slot * (size_t)n;
        for (int i = 0; i < n; i++) tmp[i] = lf_f16_to_f32(h[i]);
    } else {
        memcpy(tmp, (const float *)buf + (size_t)slot * (size_t)n, sizeof(float) * (size_t)n);
    }
    f->s->trace_cb(f->s->trace_user, layer, tag, tmp, n);
    free(tmp);
}

static void trace_emit_q8(fw_t *f, int gpu_sync, int layer, const char *tag, const block_q8 *qb, int n) {
    if (gpu_sync) lfm_gpu_sync(f->e->gpu);
    float *tmp = xalloc(sizeof(float) * (size_t)n);
    if (!tmp) return;
    const int nb = n / QK;
    for (int b = 0; b < nb; b++) {
        float d = qb[b].d;
        for (int j = 0; j < QK; j++) tmp[b * QK + j] = d * (float)qb[b].qs[j];
    }
    f->s->trace_cb(f->s->trace_user, layer, tag, tmp, n);
    free(tmp);
}

int lfm_session_completed_layers(const lfm_session *s, int *n_layers_out) {
    if (!s || !s->e || !s->e->m) return 0;
    int nl = s->e->m->cfg.n_layer;
    if (n_layers_out) *n_layers_out = nl;
    if (!s->e->gpu) return 0;
    return lfm_gpu_completed_layers(s->e->gpu, nl);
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

double lfm_estimate_pp_tps(const lfm_model *m, const lfm_engine *e, int pp_toks, int depth) {
    if (!m) return 500.0;
    const lfm_config *c = &m->cfg;
    if (pp_toks < 1) pp_toks = 1;
    if (depth < 0) depth = 0;

    double model_work = (double)c->n_layer * (double)c->n_embd * (2.0 * (double)c->n_embd + 3.0 * (double)c->n_ff);
    if (model_work <= 0.0) model_work = 1.0;

    int on_gpu = e ? lfm_engine_gpu_active(e) : 0;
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
    double nt_scale = e ? ((double)e->nt / 14.0) : 1.0;
    if (nt_scale < 0.1) nt_scale = 0.1;
    if (nt_scale > 1.5) nt_scale = 1.5;
    double depth_scale = 1.0 / (1.0 + (double)depth / 12000.0);
    return cpu_base * (ref_work / model_work) * nt_scale * depth_scale;
}

/* ---------- Inkling2 / Inkling2-Loop forward ---------- */
typedef struct {
    float *blocks_buf, *prelude, *prelude_blocks_buf, *bank_buf, *bank_out;
    float *messages, *inputs, *cur_save, *table_tmp, *moe_logits;
    int32_t *moe_ids;
    float *moe_weights, *moe_h;
    block_q8 *moe_hq;
    float *moe_out, *ctrl_gate, *ctrl_gf;
    float *conv_snaps;
    size_t conv_floats;
    int max_blocks, sconv_stride, eff_step;
} ink_ws_t;

static inline void ink_emit_moe_trace(const fw_t *f, int phys_layer, const ink_ws_t *ws) {
    if (f->s && f->s->moe_trace_cb)
        f->s->moe_trace_cb(f->s->moe_trace_user, f->pos0, f->n, phys_layer, ws->eff_step,
                           f->c->n_expert, f->c->n_expert_used, ws->moe_ids, ws->moe_weights);
}

static void run_ink_layer(fw_t *f, int il, int ip, float *cur, float **blocks, int *n_blocks,
                          const float *messages, ink_ws_t *ws) {
    lfm_engine *e = f->e;
    const lfm_config *c = f->c;
    const lfm_layer *L = &f->m->layer[ip];
    const int n = f->n, E = c->n_embd;
    const int is_swa = c->window[il] > 0;
    const int H = c->n_head, KV = lfm_layer_kv_head(c, il), D = lfm_layer_head_dim(c, il);
    const int HD = H * D, KVD = KV * D;
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];
    float *sconv_st = f->s->conv + (size_t)il * (size_t)(c->conv_k - 1) * (size_t)ws->sconv_stride;

    f->layer = il;
    f->L = L;
    memcpy(ws->cur_save, cur, (size_t)n * E * sizeof(float));

    float *in0 = ws->inputs;
    float *in1 = ws->inputs + (size_t)n * E;
    float *in2 = ws->inputs + (size_t)2 * n * E;
    if (L->attn_res_query) {
        if (is_swa) {
            ops_ink_mix(f, (const float *const *)blocks, *n_blocks, cur, L->attn_res_query, 1, in0);
            if (messages) {
                memcpy(in1, in0, (size_t)n * E * sizeof(float));
                memcpy(in2, in0, (size_t)n * E * sizeof(float));
            }
        } else {
            ops_ink_mix(f, (const float *const *)blocks, *n_blocks, cur, L->attn_res_query, 3, ws->inputs);
        }
    } else {
        memcpy(in0, cur, (size_t)n * E * sizeof(float));
        if (messages) {
            memcpy(in1, cur, (size_t)n * E * sizeof(float));
            memcpy(in2, cur, (size_t)n * E * sizeof(float));
        }
    }

    if (messages) {
        ops_ink_control(f, in0, messages,                    0, in0, ws->ctrl_gate, ws->ctrl_gf);
        ops_ink_control(f, in1, messages + (size_t)n * E,     1, in1, ws->ctrl_gate, ws->ctrl_gf);
        ops_ink_control(f, in2, messages + (size_t)2 * n * E, 2, in2, ws->ctrl_gate, ws->ctrl_gf);
    }

    if (is_swa && messages) {
        for (int t = 0; t < n; t++) {
            ops_rmsnorm(in0 + (size_t)t * E, L->attn_norm, in0 + (size_t)t * E, E, c->eps);
            ops_rmsnorm(in1 + (size_t)t * E, L->attn_norm, in1 + (size_t)t * E, E, c->eps);
            ops_rmsnorm(in2 + (size_t)t * E, L->attn_norm, in2 + (size_t)t * E, E, c->eps);
        }
    } else if (is_swa) {
        for (int t = 0; t < n; t++)
            ops_rmsnorm(in0 + (size_t)t * E, L->attn_norm, in0 + (size_t)t * E, E, c->eps);
        in1 = in0;
        in2 = in0;
    } else {
        for (int t = 0; t < n; t++) {
            ops_rmsnorm(in0 + (size_t)t * E, L->q_inp_norm, in0 + (size_t)t * E, E, c->eps);
            ops_rmsnorm(in1 + (size_t)t * E, L->k_inp_norm, in1 + (size_t)t * E, E, c->eps);
            ops_rmsnorm(in2 + (size_t)t * E, L->v_inp_norm, in2 + (size_t)t * E, E, c->eps);
        }
    }

    /* Q, R, sinks, gate from in0 */
    ops_quant(f, in0, E, E);
    mm_task t_q[] = {
        { &L->q,         b0, HD },
        { &L->attn_rel,  b1, c->n_rel * H },
        { &L->sink_proj, b2, H },
        { &L->gate,      b3, HD },
    };
    ops_mm(f, t_q, 4);
    float *sinks_save = ws->ctrl_gf;
    float *gate_save  = ws->ctrl_gf + (size_t)n * H;
    memcpy(sinks_save, b2, (size_t)n * H * sizeof(float));
    memcpy(gate_save,  b3, (size_t)n * HD * sizeof(float));

    /* K from in1 */
    ops_quant(f, in1, E, E);
    if (is_swa) {
        mm_task t_k[] = { { &L->k, b2, KVD } };
        ops_mm(f, t_k, 1);
    } else {
        mm_task t_k[] = { { &L->k, b2, KVD }, { &L->k_conv_proj, b3, c->conv_k * KV } };
        ops_mm(f, t_k, 2);
    }
    ops_ink_convolve(f, b2, KVD, L->k_conv, is_swa ? NULL : b3, KV, sconv_st, ws->sconv_stride, 0);
    ops_ink_clip_tau(f, b2, D, KV, NULL, c->qk_clip, 0);

    /* V from in2 (use cur as temporary for v_conv_proj since cur_save holds inpSA) */
    ops_quant(f, in2, E, E);
    if (is_swa) {
        mm_task t_v[] = { { &L->v, b3, KVD } };
        ops_mm(f, t_v, 1);
    } else {
        mm_task t_v[] = { { &L->v, b3, KVD }, { &L->v_conv_proj, cur, c->conv_k * KV } };
        ops_mm(f, t_v, 2);
    }
    ops_ink_convolve(f, b3, KVD, L->v_conv, is_swa ? NULL : cur, KV, sconv_st, ws->sconv_stride, KVD);
    ops_ink_kv_store(f, b2, b3);

    /* Clip Q, R (+ tau on global layers) and run attention */
    ops_ink_clip_tau(f, b0, D, H, L->q_clip, c->qk_clip, !is_swa);
    ops_ink_clip_tau(f, b1, c->n_rel, H, L->rel_clip, c->rel_clip, !is_swa);
    ops_ink_attn(f, b0, b1, sinks_save, gate_save, b2, ws->table_tmp);

    ops_quant(f, b2, HD, HD);
    mm_task t_o[] = { { &L->o, b0, E } };
    ops_mm(f, t_o, 1);
    ops_ink_convolve(f, b0, E, L->attn_post_conv, NULL, 0, sconv_st, ws->sconv_stride, 2 * KVD);

    if (ip % c->attn_res_block_size == 0) {
        float *blk_dst = ws->blocks_buf + (size_t)(*n_blocks) * n * E;
        memcpy(blk_dst, ws->cur_save, (size_t)n * E * sizeof(float));
        blocks[*n_blocks] = blk_dst;
        (*n_blocks)++;
        memcpy(cur, b0, (size_t)n * E * sizeof(float));
    } else {
        for (int i = 0; i < n * E; i++) cur[i] = ws->cur_save[i] + b0[i];
    }

    /* MoE FFN */
    memcpy(ws->cur_save, cur, (size_t)n * E * sizeof(float));
    ops_ink_mix(f, (const float *const *)blocks, *n_blocks, cur, L->ffn_res_query, 1, b0);
    if (messages)
        ops_ink_control(f, b0, messages + (size_t)3 * n * E, 3, b0, ws->ctrl_gate, ws->ctrl_gf);
    for (int t = 0; t < n; t++)
        ops_rmsnorm(b0 + (size_t)t * E, L->ffn_norm, b1 + (size_t)t * E, E, c->eps);
    ops_ink_moe(f, b1, ws->moe_out, ws->moe_logits, ws->moe_ids, ws->moe_weights, ws->moe_h, ws->moe_hq);
    ink_emit_moe_trace(f, ip, ws);
    ops_ink_convolve(f, ws->moe_out, E, L->ffn_post_conv, NULL, 0, sconv_st, ws->sconv_stride, 2 * KVD + E);
    for (int i = 0; i < n * E; i++) cur[i] = ws->cur_save[i] + ws->moe_out[i];
}

#define INK_MOE_STAGE_BYTES (256u << 20)

typedef struct {
    const qexps *gu, *dn;
    const int32_t *active_exps;
    const int32_t *exp_cnt;
    int ai_start, n_batch, E, FF;
    uint8_t *w_base;
    size_t gu_qs_b, gu_d_b, dn_qs_b, dn_d_b, exp_stride;
    qmat *qm_gu, *qm_dn;
    pool *p;
} ink_moe_stage_j_t;

static void ink_moe_stage_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    ink_moe_stage_j_t *j = c;
    const int nb_e = j->E / QK, nb_ff = j->FF / QK;
    int lo, hi;
    while (pool_next(j->p, j->n_batch, 1, &lo, &hi)) {
        for (int bi = lo; bi < hi; bi++) {
            int exp_id = j->active_exps[j->ai_start + bi];
            uint8_t *eb = j->w_base + (size_t)bi * j->exp_stride;
            uint8_t *gu_qs = eb;
            uint16_t *gu_d = (uint16_t *)(gu_qs + j->gu_qs_b);
            uint8_t *dn_qs = (uint8_t *)gu_d + j->gu_d_b;
            uint16_t *dn_d = (uint16_t *)(dn_qs + j->dn_qs_b);

            const uint8_t *gu_src = (const uint8_t *)j->gu->w + (size_t)exp_id * j->gu->expert_bytes;
            if (j->gu->type == GT_Q8_0)
                repack_q8_0((const block_q8_0 *)gu_src, nb_e, 2 * j->FF, gu_qs, gu_d);
            else if (j->gu->type == GT_NVFP4)
                repack_nvfp4((const block_nvfp4 *)gu_src, nb_e / 2, 2 * j->FF, gu_qs, gu_d);
            else
                repack_q4_0((const block_q4_0 *)gu_src, nb_e, 2 * j->FF, gu_qs, gu_d);

            const uint8_t *dn_src = (const uint8_t *)j->dn->w + (size_t)exp_id * j->dn->expert_bytes;
            if (j->dn->type == GT_Q8_0)
                repack_q8_0((const block_q8_0 *)dn_src, nb_ff, j->E, dn_qs, dn_d);
            else if (j->dn->type == GT_NVFP4)
                repack_nvfp4((const block_nvfp4 *)dn_src, nb_ff / 2, j->E, dn_qs, dn_d);
            else
                repack_q4_0((const block_q4_0 *)dn_src, nb_ff, j->E, dn_qs, dn_d);

            j->qm_gu[bi] = (qmat){ NULL, gu_qs, gu_d, NULL, j->E, 2 * j->FF, j->gu->type, NULL, 0 };
            j->qm_dn[bi] = (qmat){ NULL, dn_qs, dn_d, NULL, j->FF, j->E, j->dn->type, NULL, 0 };
        }
    }
}

static void ink_moe_prepare_batch(lfm_engine *e, const qexps *gu, const qexps *dn,
                                  const int32_t *active_exps, const int32_t *exp_cnt,
                                  const int32_t *exp_off, const int *pair_list,
                                  const uint16_t *x_norm_f16, int n, int K, int E, int FF,
                                  int ai, int n_batch, int use_pre_rp,
                                  size_t gu_qs_b, size_t gu_d_b, size_t dn_qs_b, size_t dn_d_b, size_t exp_stride,
                                  uint8_t *w_base, qmat *qm_gu, qmat *qm_dn,
                                  int32_t *tok_batch_slot, float *pair_scales, uint16_t *moe_in_f16) {
    const int pr = e->prof_on;
    double t0 = pr ? prof_now() : 0.0;
    if (use_pre_rp) {
        for (int bi = 0; bi < n_batch; bi++) {
            int exp_id = active_exps[ai + bi];
            qm_gu[bi] = (qmat){ NULL, gu->rp_qs + (size_t)exp_id * gu->rp_qs_stride,
                                      gu->rp_d  + (size_t)exp_id * gu->rp_d_stride,
                                      NULL, E, 2 * FF, gu->type, NULL, 0 };
            qm_dn[bi] = (qmat){ NULL, dn->rp_qs + (size_t)exp_id * dn->rp_qs_stride,
                                      dn->rp_d  + (size_t)exp_id * dn->rp_d_stride,
                                      NULL, FF, E, dn->type, NULL, 0 };
        }
    } else {
        ink_moe_stage_j_t sj = {
            gu, dn, active_exps, exp_cnt, ai, n_batch, E, FF,
            w_base, gu_qs_b, gu_d_b, dn_qs_b, dn_d_b, exp_stride,
            qm_gu, qm_dn, e->pool
        };
        pool_run(e->pool, ink_moe_stage_job, &sj);
    }
    double t1 = pr ? prof_now() : 0.0;

    for (int pk = 0; pk < n * K; pk++) tok_batch_slot[pk] = -1;
    int pair_off = 0;
    for (int bi = 0; bi < n_batch; bi++) {
        int exp_id = active_exps[ai + bi];
        int eoff = exp_off[exp_id], cnt = exp_cnt[exp_id];
        float g_scale = gu->scale ? gu->scale[exp_id] : 1.0f;
        for (int u = 0; u < cnt; u++) {
            int pk = pair_list[eoff + u];
            int t = pk / K;
            tok_batch_slot[pk] = pair_off + u;
            pair_scales[pair_off + u] = g_scale;
            memcpy(moe_in_f16 + (size_t)(pair_off + u) * E,
                   x_norm_f16 + (size_t)t * E, (size_t)E * sizeof(uint16_t));
        }
        pair_off += cnt;
    }
    double t2 = pr ? prof_now() : 0.0;
    if (pr) {
        e->ink_moe_prof.repack   += t1 - t0;
        e->ink_moe_prof.act_pack += t2 - t1;
    }
}

static int ink_moe_gpu_grouped(fw_t *f, const float *x_norm, float *out) {
    lfm_engine *e = f->e;
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
    const qexps *gu = &L->ffn_gate_up_exps;
    const qexps *dn = &L->ffn_down_exps;
    const int n = f->n, E = c->n_embd, FF = c->n_ff_exp, n_exp = c->n_expert, K = c->n_expert_used;

    if (!gu->rp_qs || !gu->rp_d || !dn->rp_qs || !dn->rp_d || !e->m->exp_rp_is_gpu)
        return -1;
    if ((gu->type != GT_NVFP4 && gu->type != GT_Q8_0) ||
        (dn->type != GT_NVFP4 && dn->type != GT_Q8_0) ||
        n_exp > 256 || !L->ffn_gate_inp)
        return -1;

    if (!e->moe_stage) {
        e->moe_stage = lfm_gpu_alloc_host(INK_MOE_STAGE_BYTES, 4096, &e->moe_stage_is_gpu);
        if (e->moe_stage) e->moe_stage_bytes = INK_MOE_STAGE_BYTES;
    }
    if (!e->moe_stage || !e->moe_stage_is_gpu) return -1;

    const int total_pairs = n * K;
    const int tile_m = (total_pairs >= 1024) ? 16 : 8;
    const int a_max = n_exp < total_pairs ? n_exp : total_pairs;
    const int max_tiles = (total_pairs - a_max) / tile_m + a_max;

    size_t in_bytes      = ((size_t)total_pairs * E * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    size_t gu_bytes      = ((size_t)total_pairs * 2 * FF * sizeof(float) + 63u) & ~(size_t)63u;
    size_t h_bytes       = ((size_t)total_pairs * FF * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    size_t dn_bytes      = ((size_t)total_pairs * E * sizeof(float) + 63u) & ~(size_t)63u;
    size_t pscale_bytes  = ((size_t)total_pairs * sizeof(float) + 63u) & ~(size_t)63u;
    size_t sw_bytes      = ((size_t)total_pairs * sizeof(float) + 63u) & ~(size_t)63u;
    size_t ids_bytes     = ((size_t)total_pairs * sizeof(int32_t) + 63u) & ~(size_t)63u;
    size_t slot_bytes    = ((size_t)total_pairs * sizeof(int32_t) + 63u) & ~(size_t)63u;
    size_t src_tok_bytes = ((size_t)total_pairs * sizeof(int32_t) + 63u) & ~(size_t)63u;
    size_t tiles_bytes   = ((size_t)max_tiles * 4 * sizeof(int32_t) + 63u) & ~(size_t)63u;
    size_t ntiles_bytes  = 64u;
    size_t total_bytes   = in_bytes + gu_bytes + h_bytes + dn_bytes + pscale_bytes + sw_bytes +
                           ids_bytes + slot_bytes + src_tok_bytes + tiles_bytes + ntiles_bytes;
    if (total_bytes > e->moe_stage_bytes) return -1;

    uint8_t *p = (uint8_t *)e->moe_stage;
    uint16_t *moe_in_f16    = (uint16_t *)p; p += in_bytes;
    float    *moe_gu_out    = (float *)p;    p += gu_bytes;
    uint16_t *moe_h_f16     = (uint16_t *)p; p += h_bytes;
    float    *moe_dn_out    = (float *)p;    p += dn_bytes;
    float    *pair_scales   = (float *)p;    p += pscale_bytes;
    float    *scaled_weights= (float *)p;    p += sw_bytes;
    int32_t  *moe_ids       = (int32_t *)p;  p += ids_bytes;
    int32_t  *tok_batch_slot= (int32_t *)p;  p += slot_bytes;
    int32_t  *pair_src_tok  = (int32_t *)p;  p += src_tok_bytes;
    int32_t  *tiles         = (int32_t *)p;  p += tiles_bytes;
    int32_t  *n_tiles_ptr   = (int32_t *)p;

    if (lfm_gpu_ink_moe_route_top8(e->gpu, x_norm, L->ffn_gate_inp, L->exp_probs_b, dn->scale,
                                   moe_ids, scaled_weights, n, E, n_exp, K, c->expert_weights_scale) != 0)
        return -1;
    if (lfm_gpu_ink_moe_bucket_plan(e->gpu, moe_ids, gu->scale, tok_batch_slot, pair_src_tok,
                                    pair_scales, tiles, n_tiles_ptr, total_pairs, K, n_exp, tile_m) != 0)
        return -1;
    if (lfm_gpu_ink_moe_scatter_in_f16(e->gpu, x_norm, pair_src_tok, moe_in_f16, E, total_pairs) != 0)
        return -1;
    if (lfm_gpu_mm_q_f16_grouped(e->gpu, gu->type, gu->rp_qs, gu->rp_d,
                                 (uint64_t)gu->rp_qs_stride, (uint64_t)gu->rp_d_stride,
                                 moe_gu_out, moe_in_f16, tiles, n_tiles_ptr, max_tiles,
                                 2 * FF, 2 * FF, E, tile_m) != 0)
        return -1;
    if (lfm_gpu_ink_situ_f16(e->gpu, moe_gu_out, moe_h_f16, pair_scales, total_pairs, FF,
                             c->situ_beta, c->situ_linear_beta) != 0)
        return -1;
    if (lfm_gpu_mm_q_f16_grouped(e->gpu, dn->type, dn->rp_qs, dn->rp_d,
                                 (uint64_t)dn->rp_qs_stride, (uint64_t)dn->rp_d_stride,
                                 moe_dn_out, moe_h_f16, tiles, n_tiles_ptr, max_tiles,
                                 E, E, FF, tile_m) != 0)
        return -1;
    if (lfm_gpu_ink_moe_scatter_add(e->gpu, out, moe_dn_out, tok_batch_slot, scaled_weights,
                                    n, K, E, 1) != 0)
        return -1;

    if (e->prof_on) {
        e->ink_moe_prof.calls++;
        e->ink_moe_prof.n_batches++;
    }
    return 0;
}

static int ink_moe_gpu(fw_t *f, const float *x_norm, float *out, ink_ws_t *ws) {
    lfm_engine *e = f->e;
    const lfm_config *c = f->c;
    const qexps *gu = &f->L->ffn_gate_up_exps;
    const qexps *dn = &f->L->ffn_down_exps;
    const int n = f->n, E = c->n_embd, FF = c->n_ff_exp, n_exp = c->n_expert, K = c->n_expert_used;

    if ((gu->type != GT_IQ4_NL && gu->type != GT_Q8_0 && gu->type != GT_Q4_0 && gu->type != GT_NVFP4) ||
        (dn->type != GT_IQ4_NL && dn->type != GT_Q8_0 && dn->type != GT_Q4_0 && dn->type != GT_NVFP4))
        return -1;

    if (!e->moe_stage) {
        e->moe_stage = lfm_gpu_alloc_host(INK_MOE_STAGE_BYTES, 4096, &e->moe_stage_is_gpu);
        if (e->moe_stage) e->moe_stage_bytes = INK_MOE_STAGE_BYTES;
    }
    if (!e->moe_stage || !e->moe_stage_is_gpu) return -1;

    ops_ink_moe_route(f, x_norm, ws->moe_logits, ws->moe_ids, ws->moe_weights);

    int exp_cnt[256] = { 0 }, exp_off[256] = { 0 }, exp_cur[256] = { 0 }, active_exps[256];
    int n_active = 0;
    for (int pk = 0; pk < n * K; pk++) exp_cnt[ws->moe_ids[pk]]++;
    int off = 0;
    for (int e_id = 0; e_id < n_exp; e_id++) {
        exp_off[e_id] = off;
        exp_cur[e_id] = off;
        off += exp_cnt[e_id];
        if (exp_cnt[e_id] > 0) active_exps[n_active++] = e_id;
    }
    if (n_active == 0) return 0;

    int *pair_list = malloc((size_t)n * K * sizeof(int));
    if (!pair_list) return -1;
    for (int pk = 0; pk < n * K; pk++) {
        int e_id = ws->moe_ids[pk];
        pair_list[exp_cur[e_id]++] = pk;
    }

    int max_batch_pairs = n * K < 1024 ? n * K : 1024;
    if (max_batch_pairs < n) max_batch_pairs = n;

    size_t in_bytes     = ((size_t)max_batch_pairs * E * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    size_t xnf16_bytes  = ((size_t)n * E * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    size_t gu_bytes     = ((size_t)max_batch_pairs * 2 * FF * sizeof(float) + 63u) & ~(size_t)63u;
    size_t h_bytes      = ((size_t)max_batch_pairs * FF * sizeof(uint16_t) + 63u) & ~(size_t)63u;
    size_t dn_bytes     = ((size_t)max_batch_pairs * E * sizeof(float) + 63u) & ~(size_t)63u;
    size_t pscale_bytes = ((size_t)max_batch_pairs * sizeof(float) + 63u) & ~(size_t)63u;
    size_t sw_bytes     = ((size_t)n * K * sizeof(float) + 63u) & ~(size_t)63u;
    size_t slot_bytes   = ((size_t)n * K * sizeof(int32_t) + 4095u) & ~(size_t)4095u;
    size_t scratch_bytes = 2 * in_bytes + xnf16_bytes + gu_bytes + h_bytes + dn_bytes +
                           2 * pscale_bytes + sw_bytes + 2 * slot_bytes;
    if (scratch_bytes >= e->moe_stage_bytes) { free(pair_list); return -1; }

    uint8_t *base = (uint8_t *)e->moe_stage;
    uint8_t *p = base;
    uint16_t *moe_in_f16[2];
    moe_in_f16[0]           = (uint16_t *)p; p += in_bytes;
    moe_in_f16[1]           = (uint16_t *)p; p += in_bytes;
    uint16_t *x_norm_f16    = (uint16_t *)p; p += xnf16_bytes;
    float    *moe_gu_out    = (float *)p;    p += gu_bytes;
    uint16_t *moe_h_f16     = (uint16_t *)p; p += h_bytes;
    float    *moe_dn_out    = (float *)p;    p += dn_bytes;
    float    *pair_scales[2];
    pair_scales[0]          = (float *)p;    p += pscale_bytes;
    pair_scales[1]          = (float *)p;    p += pscale_bytes;
    float    *scaled_weights = (float *)p;   p += sw_bytes;
    int32_t  *tok_batch_slot[2];
    tok_batch_slot[0]       = (int32_t *)p;  p += slot_bytes;
    tok_batch_slot[1]       = (int32_t *)p;  p += slot_bytes;

    size_t w_cap_half       = ((e->moe_stage_bytes - scratch_bytes) / 2u) & ~(size_t)63u;
    uint8_t *w_base[2]      = { p, p + w_cap_half };

    for (int pk = 0; pk < n * K; pk++) {
        float ds = dn->scale ? dn->scale[ws->moe_ids[pk]] : 1.0f;
        scaled_weights[pk] = ws->moe_weights[pk] * ds;
    }

    size_t ng_gu = (size_t)((2 * FF + 7) / 8), nb_e = (size_t)(E / QK);
    size_t ng_dn = (size_t)((E + 7) / 8), nb_ff = (size_t)(FF / QK);
    size_t gu_qs_b = ng_gu * nb_e * (gu->type == GT_Q8_0 ? 256u : 128u);
    size_t gu_d_b  = ng_gu * nb_e * 8u * sizeof(uint16_t);
    size_t dn_qs_b = ng_dn * nb_ff * (dn->type == GT_Q8_0 ? 256u : 128u);
    size_t dn_d_b  = ng_dn * nb_ff * 8u * sizeof(uint16_t);
    const int use_pre_rp = (gu->rp_qs && gu->rp_d && dn->rp_qs && dn->rp_d && e->m->exp_rp_is_gpu);
    size_t exp_stride = (gu_qs_b + gu_d_b + dn_qs_b + dn_d_b + 63u) & ~(size_t)63u;
    int max_exps_batch = use_pre_rp ? n_active : (int)(w_cap_half / exp_stride);
    if (max_exps_batch < 1) { free(pair_list); return -1; }

    int b_ai[256], b_end[256], b_pairs[256], n_batches = 0;
    for (int ai = 0; ai < n_active; ) {
        int ai_end = ai, batch_pairs = 0;
        while (ai_end < n_active && (ai_end - ai) < max_exps_batch) {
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

    const int pr = e->prof_on;
    if (pr) {
        e->ink_moe_prof.calls++;
        e->ink_moe_prof.n_exps += n_active;
        e->ink_moe_prof.n_batches += n_batches;
    }

    double t_xnf16_0 = pr ? prof_now() : 0.0;
    for (int i = 0; i < n * E; i++) x_norm_f16[i] = lf_f32_to_f16(x_norm[i]);
    if (pr) e->ink_moe_prof.act_pack += prof_now() - t_xnf16_0;

    qmat qm_gu[2][256], qm_dn[2][256];

    ink_moe_prepare_batch(e, gu, dn, active_exps, exp_cnt, exp_off, pair_list, x_norm_f16,
                          n, K, E, FF, b_ai[0], b_end[0] - b_ai[0], use_pre_rp,
                          gu_qs_b, gu_d_b, dn_qs_b, dn_d_b, exp_stride,
                          w_base[0], qm_gu[0], qm_dn[0],
                          tok_batch_slot[0], pair_scales[0], moe_in_f16[0]);

    for (int b = 0; b < n_batches; b++) {
        int slot = b & 1;
        int ai = b_ai[b], n_batch = b_end[b] - ai, batch_pairs = b_pairs[b];
        double tg0 = pr ? prof_now() : 0.0;

        int pair_off = 0;
        for (int bi = 0; bi < n_batch; bi++) {
            int cnt = exp_cnt[active_exps[ai + bi]];
            mm_task t_gu = { &qm_gu[slot][bi], moe_gu_out + (size_t)pair_off * 2 * FF, 2 * FF };
            if (lfm_gpu_mm_q_f16_async(e->gpu, &t_gu, 1, moe_in_f16[slot] + (size_t)pair_off * E, E, cnt) != 0) {
                free(pair_list); return -1;
            }
            pair_off += cnt;
        }
        if (lfm_gpu_ink_situ_f16(e->gpu, moe_gu_out, moe_h_f16, pair_scales[slot], batch_pairs, FF,
                                 c->situ_beta, c->situ_linear_beta) != 0) {
            free(pair_list); return -1;
        }
        pair_off = 0;
        for (int bi = 0; bi < n_batch; bi++) {
            int cnt = exp_cnt[active_exps[ai + bi]];
            mm_task t_dn = { &qm_dn[slot][bi], moe_dn_out + (size_t)pair_off * E, E };
            if (lfm_gpu_mm_q_f16_async(e->gpu, &t_dn, 1, moe_h_f16 + (size_t)pair_off * FF, FF, cnt) != 0) {
                free(pair_list); return -1;
            }
            pair_off += cnt;
        }
        if (lfm_gpu_ink_moe_scatter_add(e->gpu, out, moe_dn_out, tok_batch_slot[slot],
                                        scaled_weights, n, K, E, b == 0 ? 1 : 0) != 0) {
            free(pair_list); return -1;
        }
        if (b + 1 < n_batches) {
            lfm_gpu_moe_signal(e->gpu, slot);
            int next_slot = (b + 1) & 1;
            if (b >= 1 && lfm_gpu_moe_wait(e->gpu, next_slot) != 0) {
                free(pair_list); return -1;
            }
            double tg1 = pr ? prof_now() : 0.0;
            if (pr) e->ink_moe_prof.gpu_moe += tg1 - tg0;

            ink_moe_prepare_batch(e, gu, dn, active_exps, exp_cnt, exp_off, pair_list, x_norm_f16,
                                  n, K, E, FF, b_ai[b + 1], b_end[b + 1] - b_ai[b + 1], use_pre_rp,
                                  gu_qs_b, gu_d_b, dn_qs_b, dn_d_b, exp_stride,
                                  w_base[next_slot], qm_gu[next_slot], qm_dn[next_slot],
                                  tok_batch_slot[next_slot], pair_scales[next_slot], moe_in_f16[next_slot]);
        } else {
            if (lfm_gpu_sync(e->gpu) != 0) { free(pair_list); return -1; }
            double tg1 = pr ? prof_now() : 0.0;
            if (pr) e->ink_moe_prof.gpu_moe += tg1 - tg0;
        }
    }

    free(pair_list);
    return 0;
}


static int run_ink_layer_gpu(fw_t *f, int il, int ip, float *cur, float **blocks, int *n_blocks,
                             const float *messages, ink_ws_t *ws) {
    lfm_engine *e = f->e;
    const lfm_config *c = f->c;
    const lfm_layer *L = &f->m->layer[ip];
    const int n = f->n, E = c->n_embd;
    const int is_swa = c->window[il] > 0;
    const int H = c->n_head, KV = lfm_layer_kv_head(c, il), D = lfm_layer_head_dim(c, il);
    const int HD = H * D, KVD = KV * D;
    const int a = f->s->attn_idx[il];
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];
    float *sconv_st = f->s->conv + (size_t)il * (size_t)(c->conv_k - 1) * (size_t)ws->sconv_stride;
    const size_t snap_layer_off = (size_t)il * (size_t)(c->conv_k - 1) * (size_t)ws->sconv_stride;
    const float inv_floor = 1.0f / (float)c->log_scale_floor;

    f->layer = il;
    f->L = L;
    lfm_gpu_copy_f32(e->gpu, ws->cur_save, cur, (size_t)n * E);

    float *in0 = ws->inputs;
    float *in1 = ws->inputs + (size_t)n * E;
    float *in2 = ws->inputs + (size_t)2 * n * E;
    if (L->attn_res_query) {
        if (is_swa) {
            lfm_gpu_ink_mix(e->gpu, ws->blocks_buf, *n_blocks, cur, L->attn_res_query, 1, in0, n, E);
            if (messages) {
                lfm_gpu_copy_f32(e->gpu, in1, in0, (size_t)n * E);
                lfm_gpu_copy_f32(e->gpu, in2, in0, (size_t)n * E);
            }
        } else {
            lfm_gpu_ink_mix(e->gpu, ws->blocks_buf, *n_blocks, cur, L->attn_res_query, 3, ws->inputs, n, E);
        }
    } else {
        lfm_gpu_copy_f32(e->gpu, in0, cur, (size_t)n * E);
        if (messages) {
            lfm_gpu_copy_f32(e->gpu, in1, cur, (size_t)n * E);
            lfm_gpu_copy_f32(e->gpu, in2, cur, (size_t)n * E);
        }
    }

    if (messages) {
        lfm_gpu_ink_control(e->gpu, in0, messages,                    L->loop_ctrl_down[0], L->loop_ctrl_gain[0], L->loop_ctrl_forget[0], in0, ws->ctrl_gate, ws->ctrl_gf, n, E, c->loop_gate_rank);
        lfm_gpu_ink_control(e->gpu, in1, messages + (size_t)n * E,     L->loop_ctrl_down[1], L->loop_ctrl_gain[1], L->loop_ctrl_forget[1], in1, ws->ctrl_gate, ws->ctrl_gf, n, E, c->loop_gate_rank);
        lfm_gpu_ink_control(e->gpu, in2, messages + (size_t)2 * n * E, L->loop_ctrl_down[2], L->loop_ctrl_gain[2], L->loop_ctrl_forget[2], in2, ws->ctrl_gate, ws->ctrl_gf, n, E, c->loop_gate_rank);
    } else if (is_swa) {
        in1 = in0;
        in2 = in0;
    }

    /* Q, R, sinks, gate from in0 */
    lfm_gpu_rmsnorm_f16(e->gpu, in0, E, is_swa ? L->attn_norm : L->q_inp_norm, e->ha, E, n, E, c->eps);
    mm_task t_q[] = {
        { &L->q,         b0, HD },
        { &L->attn_rel,  b1, c->n_rel * H },
        { &L->sink_proj, b2, H },
        { &L->gate,      b3, HD },
    };
    lfm_gpu_mm_q_f16_async(e->gpu, t_q, 4, e->ha, E, n);
    float *sinks_save = ws->ctrl_gf;
    float *gate_save  = ws->ctrl_gf + (size_t)n * H;
    lfm_gpu_copy_f32(e->gpu, sinks_save, b2, (size_t)n * H);
    lfm_gpu_copy_f32(e->gpu, gate_save,  b3, (size_t)n * HD);

    /* K from in1 */
    if (!is_swa || messages)
        lfm_gpu_rmsnorm_f16(e->gpu, in1, E, is_swa ? L->attn_norm : L->k_inp_norm, e->ha, E, n, E, c->eps);
    if (is_swa) {
        mm_task t_k[] = { { &L->k, b2, KVD } };
        lfm_gpu_mm_q_f16_async(e->gpu, t_k, 1, e->ha, E, n);
    } else {
        mm_task t_k[] = { { &L->k, b2, KVD }, { &L->k_conv_proj, b3, c->conv_k * KV } };
        lfm_gpu_mm_q_f16_async(e->gpu, t_k, 2, e->ha, E, n);
    }
    lfm_gpu_ink_convolve(e->gpu, b2, KVD, L->k_conv, is_swa ? NULL : b3, KV, sconv_st, ws->sconv_stride, 0, n, c->conv_k,
                         ws->conv_snaps, ws->conv_floats, snap_layer_off);
    lfm_gpu_ink_clip_tau(e->gpu, b2, D, KV, NULL, c->qk_clip, 0, f->pos0, c->log_scale_alpha, inv_floor, n);

    /* V from in2 */
    if (!is_swa || messages)
        lfm_gpu_rmsnorm_f16(e->gpu, in2, E, is_swa ? L->attn_norm : L->v_inp_norm, e->ha, E, n, E, c->eps);
    if (is_swa) {
        mm_task t_v[] = { { &L->v, b3, KVD } };
        lfm_gpu_mm_q_f16_async(e->gpu, t_v, 1, e->ha, E, n);
    } else {
        mm_task t_v[] = { { &L->v, b3, KVD }, { &L->v_conv_proj, cur, c->conv_k * KV } };
        lfm_gpu_mm_q_f16_async(e->gpu, t_v, 2, e->ha, E, n);
    }
    lfm_gpu_ink_convolve(e->gpu, b3, KVD, L->v_conv, is_swa ? NULL : cur, KV, sconv_st, ws->sconv_stride, KVD, n, c->conv_k,
                         ws->conv_snaps, ws->conv_floats, snap_layer_off + (size_t)KVD);
    lfm_gpu_ink_kv_store_f16(e->gpu, b2, b3, f->s->kc[a], f->s->vc[a], f->pos0, f->s->win_a[a], f->s->cap_a[a], c->eps, n, KV, D);

    /* Clip Q, R (+ tau on global layers) and run attention -> e->ha */
    lfm_gpu_ink_clip_tau(e->gpu, b0, D, H, L->q_clip, c->qk_clip, !is_swa, f->pos0, c->log_scale_alpha, inv_floor, n);
    lfm_gpu_ink_clip_tau(e->gpu, b1, c->n_rel, H, L->rel_clip, c->rel_clip, !is_swa, f->pos0, c->log_scale_alpha, inv_floor, n);
    const int n_ext = c->window[il] > 0 ? c->window[il] : c->n_rel_extent;
    lfm_gpu_ink_rel_table(e->gpu, b1, L->rel_bias, sinks_save, ws->table_tmp, f->pos0, n, H, c->n_rel, n_ext);
    lfm_gpu_ink_attn_flash(e->gpu, b0, HD, f->s->kc[a], f->s->vc[a], ws->table_tmp, n_ext, sinks_save,
                           gate_save, HD, NULL, HD, e->ha, f->pos0, f->s->win_a[a], f->s->cap_a[a],
                           1.0f / sqrtf((float)D), n, H, KV, D);

    mm_task t_o[] = { { &L->o, b0, E } };
    lfm_gpu_mm_q_f16_async(e->gpu, t_o, 1, e->ha, HD, n);
    lfm_gpu_ink_convolve(e->gpu, b0, E, L->attn_post_conv, NULL, 0, sconv_st, ws->sconv_stride, 2 * KVD, n, c->conv_k,
                         ws->conv_snaps, ws->conv_floats, snap_layer_off + (size_t)2 * KVD);

    if (ip % c->attn_res_block_size == 0) {
        float *blk_dst = ws->blocks_buf + (size_t)(*n_blocks) * n * E;
        lfm_gpu_copy_f32(e->gpu, blk_dst, ws->cur_save, (size_t)n * E);
        blocks[*n_blocks] = blk_dst;
        (*n_blocks)++;
        lfm_gpu_copy_f32(e->gpu, cur, b0, (size_t)n * E);
    } else {
        lfm_gpu_add_f32(e->gpu, cur, ws->cur_save, b0, (size_t)n * E);
    }

    /* MoE FFN */
    lfm_gpu_copy_f32(e->gpu, ws->cur_save, cur, (size_t)n * E);
    lfm_gpu_ink_mix(e->gpu, ws->blocks_buf, *n_blocks, cur, L->ffn_res_query, 1, b0, n, E);
    if (messages)
        lfm_gpu_ink_control(e->gpu, b0, messages + (size_t)3 * n * E, L->loop_ctrl_down[3], L->loop_ctrl_gain[3], L->loop_ctrl_forget[3], b0, ws->ctrl_gate, ws->ctrl_gf, n, E, c->loop_gate_rank);
    lfm_gpu_rmsnorm_f32(e->gpu, b0, E, L->ffn_norm, b1, E, n, E, c->eps);

    if (ink_moe_gpu_grouped(f, b1, ws->moe_out) != 0) {
        lfm_gpu_sync(e->gpu);
        if (ink_moe_gpu(f, b1, ws->moe_out, ws) != 0) {
            ops_ink_moe(f, b1, ws->moe_out, ws->moe_logits, ws->moe_ids, ws->moe_weights, ws->moe_h, ws->moe_hq);
        }
    }
    ink_emit_moe_trace(f, ip, ws);
    lfm_gpu_ink_convolve(e->gpu, ws->moe_out, E, L->ffn_post_conv, NULL, 0, sconv_st, ws->sconv_stride, 2 * KVD + E, n, c->conv_k,
                         ws->conv_snaps, ws->conv_floats, snap_layer_off + (size_t)2 * KVD + E);
    lfm_gpu_add_f32(e->gpu, cur, ws->cur_save, ws->moe_out, (size_t)n * E);
    return 0;
}


static void dspark_tap_step(fw_t *f, int eff_step, const float *cur, int gpu_ink) {
    if (!f->dspark_tap) return;
    const int n_taps = f->dspark_n_taps;
    const int E = f->c->n_embd, n = f->n;
    int synced = 0;
    for (int k = 0; k < n_taps; k++) {
        if (f->dspark_target_layers[k] == eff_step) {
            if (gpu_ink && !synced) { lfm_gpu_sync(f->e->gpu); synced = 1; }
            for (int t = 0; t < n; t++) {
                memcpy(f->dspark_tap + ((size_t)t * n_taps + k) * E,
                       cur + (size_t)t * E, (size_t)E * sizeof(float));
            }
        }
    }
}

static int run_chunk_inkling2(fw_t *f, const int32_t *tok, const float *embd, float *logits) {
    lfm_engine *e = f->e;
    const lfm_config *c = f->c;
    const int n = f->n, E = c->n_embd;
    const int has_trace = (f->s && f->s->trace_cb != NULL);
    int gpu_ink = !has_trace && !f->kv_readonly && !f->kc_override &&
                  lfm_engine_gpu_active(e) && e->act_f16 && !e->fp16 &&
                  (e->gpu_mode == 2 || f->n >= e->gpu_min_n) &&
                  f->s->kv_eb == 2 && c->head_dim == 128 &&
                  (E % QK) == 0 && (c->n_ff_exp % QK) == 0 &&
                  f->m->vec_is_gpu && e->ink_is_gpu && e->ha_is_gpu;
    if (gpu_ink && f->conv_snaps && f->conv_bytes > 0) {
        size_t need_snaps = (size_t)n * f->conv_bytes;
        if (need_snaps > f->s->conv_snaps_gpu_bytes) {
            int is_gpu = 0;
            float *buf = lfm_gpu_alloc_host(need_snaps, 4096, &is_gpu);
            if (buf && is_gpu) {
                lfm_gpu_free_host(f->s->conv_snaps_gpu, f->s->conv_snaps_gpu_is_gpu);
                f->s->conv_snaps_gpu = buf;
                f->s->conv_snaps_gpu_bytes = need_snaps;
                f->s->conv_snaps_gpu_is_gpu = is_gpu;
            } else {
                lfm_gpu_free_host(buf, is_gpu);
                gpu_ink = 0;
            }
        }
    }
    pool_set_spin(e->pool, !gpu_ink);
    const int n_phys = c->n_phys_layer > 0 ? c->n_phys_layer : c->n_layer;
    const int blk_sz = c->attn_res_block_size > 0 ? c->attn_res_block_size : 6;
    const int max_blocks = (n_phys + blk_sz - 1) / blk_sz + 2;
    const int n_ext = c->n_rel_extent > 0 ? c->n_rel_extent : 1024;
    const int hd = c->n_head * c->head_dim, kvd = c->n_kv_head * c->head_dim;
    const int gf_sz = imax(2 * E, c->n_head + hd + 2 * kvd);
    const int nb_ff = c->n_ff_exp / QK;

    ink_ws_t ws;
    float *p = e->ink_buf;
    ws.blocks_buf         = p; p += (size_t)max_blocks * n * E;
    ws.prelude            = p; p += (size_t)n * E;
    ws.prelude_blocks_buf = p; p += (size_t)max_blocks * n * E;
    ws.bank_buf           = p; p += (size_t)max_blocks * n * E;
    ws.bank_out           = p; p += (size_t)n * E;
    ws.messages           = p; p += (size_t)4 * n * E;
    ws.inputs             = p; p += (size_t)3 * n * E;
    ws.cur_save           = p; p += (size_t)n * E;
    ws.ctrl_gf            = p; p += (size_t)n * gf_sz;
    ws.table_tmp          = p; p += (size_t)n * c->n_head * n_ext;
    ws.moe_logits         = p; p += (size_t)n * c->n_expert;
    ws.moe_ids            = (int32_t *)p; p += (size_t)n * c->n_expert_used;
    ws.moe_weights        = p; p += (size_t)n * c->n_expert_used;
    ws.moe_h              = p; p += (size_t)n * c->n_expert_used * c->n_ff_exp;
    ws.moe_hq             = (block_q8 *)p; p += (size_t)n * c->n_expert_used * nb_ff * ((sizeof(block_q8) + 3) / 4);
    ws.moe_out            = p; p += (size_t)n * E;
    ws.ctrl_gate          = p;
    ws.conv_snaps         = (gpu_ink && f->conv_snaps && f->conv_bytes > 0) ? f->s->conv_snaps_gpu : NULL;
    ws.conv_floats        = f->conv_bytes / sizeof(float);
    ws.max_blocks         = max_blocks;
    ws.sconv_stride       = ink_sconv_stride(c);

    if (embd) memcpy(e->x, embd, (size_t)n * E * sizeof(float));
    else      ops_embed(f, tok);

    float *cur = e->x;
    float *blocks[64];
    int n_blocks = 0;

    const int is_loop = (c->arch == ARCH_INKLING2_LOOP);
    const int start = is_loop ? c->loop_start : n_phys;
    const int end   = is_loop ? c->loop_end   : n_phys;
    const int n_passes = is_loop ? c->loop_count : 1;

    for (int il = 0; il < start; il++) {
        if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) {
            if (gpu_ink) lfm_gpu_sync(e->gpu);
            return -3;
        }
        ws.eff_step = il;
        dspark_tap_step(f, ws.eff_step, cur, gpu_ink);
        if (gpu_ink) run_ink_layer_gpu(f, il, il, cur, blocks, &n_blocks, NULL, &ws);
        else         run_ink_layer(f, il, il, cur, blocks, &n_blocks, NULL, &ws);
        if (f->n > 1 && !f->conv_snaps && f->s && f->s->layer_cb)
            f->s->layer_cb(f->s->layer_cb_user, il + 1, c->n_layer);
    }

    if (is_loop) {
        if (gpu_ink) lfm_gpu_copy_f32(e->gpu, ws.prelude, cur, (size_t)n * E);
        else         memcpy(ws.prelude, cur, (size_t)n * E * sizeof(float));
        int prelude_nb = n_blocks;
        if (gpu_ink) {
            if (prelude_nb > 0) lfm_gpu_copy_f32(e->gpu, ws.prelude_blocks_buf, ws.blocks_buf, (size_t)prelude_nb * n * E);
        } else {
            for (int b = 0; b < prelude_nb; b++)
                memcpy(ws.prelude_blocks_buf + (size_t)b * n * E, blocks[b], (size_t)n * E * sizeof(float));
        }

        for (int pass = 0; pass < n_passes; pass++) {
            float *bank[64];
            int n_bank = 0;
            if (pass > 0) {
                n_bank = n_blocks - (prelude_nb + 1);
                if (gpu_ink) {
                    if (n_bank > 0)
                        lfm_gpu_copy_f32(e->gpu, ws.bank_buf, ws.blocks_buf + (size_t)(prelude_nb + 1) * n * E, (size_t)n_bank * n * E);
                    lfm_gpu_copy_f32(e->gpu, ws.bank_out, cur, (size_t)n * E);
                    lfm_gpu_copy_f32(e->gpu, cur, ws.prelude, (size_t)n * E);
                    n_blocks = prelude_nb;
                    if (prelude_nb > 0)
                        lfm_gpu_copy_f32(e->gpu, ws.blocks_buf, ws.prelude_blocks_buf, (size_t)prelude_nb * n * E);
                    for (int b = 0; b < prelude_nb; b++) blocks[b] = ws.blocks_buf + (size_t)b * n * E;
                } else {
                    for (int b = 0; b < n_bank; b++) {
                        float *bd = ws.bank_buf + (size_t)b * n * E;
                        memcpy(bd, blocks[prelude_nb + 1 + b], (size_t)n * E * sizeof(float));
                        bank[b] = bd;
                    }
                    memcpy(ws.bank_out, cur, (size_t)n * E * sizeof(float));
                    memcpy(cur, ws.prelude, (size_t)n * E * sizeof(float));
                    n_blocks = prelude_nb;
                    for (int b = 0; b < prelude_nb; b++) {
                        float *bd = ws.blocks_buf + (size_t)b * n * E;
                        memcpy(bd, ws.prelude_blocks_buf + (size_t)b * n * E, (size_t)n * E * sizeof(float));
                        blocks[b] = bd;
                    }
                }
            }
            for (int ip = start; ip < end; ip++) {
                if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) {
                    if (gpu_ink) lfm_gpu_sync(e->gpu);
                    return -3;
                }
                int il = (pass == 0) ? ip : n_phys + (pass - 1) * (end - start) + (ip - start);
                const float *msgs = NULL;
                if (pass > 0) {
                    if (gpu_ink) lfm_gpu_ink_mix(e->gpu, ws.bank_buf, n_bank, ws.bank_out,
                                                 f->m->layer[ip].loop_msg_query, 4, ws.messages, n, E);
                    else         ops_ink_mix(f, (const float *const *)bank, n_bank, ws.bank_out,
                                             f->m->layer[ip].loop_msg_query, 4, ws.messages);
                    msgs = ws.messages;
                }
                ws.eff_step = start + pass * (end - start) + (ip - start);
                dspark_tap_step(f, ws.eff_step, cur, gpu_ink);
                if (gpu_ink) run_ink_layer_gpu(f, il, ip, cur, blocks, &n_blocks, msgs, &ws);
                else         run_ink_layer(f, il, ip, cur, blocks, &n_blocks, msgs, &ws);
                if (f->n > 1 && !f->conv_snaps && f->s && f->s->layer_cb) {
                    int done = start + pass * (end - start) + (ip - start) + 1;
                    f->s->layer_cb(f->s->layer_cb_user, done, c->n_layer);
                }
            }
        }
    }

    for (int ip = end; ip < n_phys; ip++) {
        if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) {
            if (gpu_ink) lfm_gpu_sync(e->gpu);
            return -3;
        }
        int il = is_loop ? (n_phys + (n_passes - 1) * (end - start) + (ip - end)) : ip;
        /* Wait: in inkling2-loop.cpp, postlude uses il = ip (18..23), NOT n_phys + ...! */
        (void)il;
        ws.eff_step = is_loop ? start + n_passes * (end - start) + (ip - end) : ip;
        dspark_tap_step(f, ws.eff_step, cur, gpu_ink);
        if (gpu_ink) run_ink_layer_gpu(f, ip, ip, cur, blocks, &n_blocks, NULL, &ws);
        else         run_ink_layer(f, ip, ip, cur, blocks, &n_blocks, NULL, &ws);
        if (f->n > 1 && !f->conv_snaps && f->s && f->s->layer_cb) {
            int done = (is_loop ? start + n_passes * (end - start) + (ip - end) : ip) + 1;
            f->s->layer_cb(f->s->layer_cb_user, done, c->n_layer);
        }
    }

    if (gpu_ink) {
        lfm_gpu_ink_mix(e->gpu, ws.blocks_buf, n_blocks, cur, f->m->output_res_query, 1, e->b[0], n, E);
        lfm_gpu_copy_f32(e->gpu, e->x, e->b[0], (size_t)n * E);
        lfm_gpu_sync(e->gpu);
        if (ws.conv_snaps) memcpy(f->conv_snaps, ws.conv_snaps, (size_t)n * f->conv_bytes);
    } else {
        ops_ink_mix(f, (const float *const *)blocks, n_blocks, cur, f->m->output_res_query, 1, e->b[0]);
        memcpy(e->x, e->b[0], (size_t)n * E * sizeof(float));
    }
    if (f->dspark_tap) {
        for (int k = 0; k < f->dspark_n_taps; k++) {
            if (f->dspark_target_layers[k] == c->n_layer) {
                for (int t = 0; t < n; t++) {
                    ops_rmsnorm(e->x + (size_t)t * E, f->m->out_norm,
                                f->dspark_tap + ((size_t)t * f->dspark_n_taps + k) * E, E, c->eps);
                }
            }
        }
    }
    if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) return -3;
    if (logits) ops_head(f, logits);
    if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) return -3;
    return 0;
}


/* ---------- forward ---------- */
static void task_had_params(const fw_t *f, const qmat *m, int *hb, const int8_t **sign,
                            int *nk, int *rep, int *hd) {
    *hb = m ? m->had_block : 0;
    *sign = m ? m->had_sign : NULL;
    if (*hb && f->L && f->c && f->c->kind[f->layer] == L_GDN &&
        m == &f->L->out_proj && f->c->gdn_v_grouped) {
        *nk = f->c->ssm_n_group;
        const int nv = f->c->ssm_dt_rank;
        *rep = nv / *nk;
        *hd = m->in / nv;
    } else {
        *nk = *rep = *hd = 0;
    }
}

static int task_had_batch_end(const fw_t *f, const mm_task *tasks, int i0, int nt,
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

static int gpu_mm_had_f32(fw_t *f, const mm_task *tasks, int nt, float *fa_in, int ld_in) {
    lfm_engine *e = f->e;
    for (int i0 = 0; i0 < nt;) {
        int hb = 0, nk = 0, rep = 0, hd = 0;
        const int8_t *sign = NULL;
        const int i1 = task_had_batch_end(f, tasks, i0, nt, &hb, &sign, &nk, &rep, &hd);
        const int K = tasks[i0].m->in;
        const float *act = fa_in;
        int ld_act = ld_in;
        if (hb != 0) {
            if (lfm_gpu_hadamard_f32(e->gpu, fa_in, ld_in, e->had, K, sign, K, hb, nk, rep, hd, f->n) != 0)
                return -1;
            act = e->had;
            ld_act = K;
        }
        if (lfm_gpu_mm_q_f32_async(e->gpu, tasks + i0, i1 - i0, act, ld_act, f->n) != 0)
            return -1;
        i0 = i1;
    }
    return 0;
}


static int gpu_mm_had_f16(fw_t *f, int gpu_sys_f16, int gpu_had_q8,
                          const mm_task *tasks, int nt, void *ha_in, int ld_in) {
    lfm_engine *e = f->e;
    for (int i0 = 0; i0 < nt;) {
        int hb = 0, nk = 0, rep = 0, hd = 0;
        const int8_t *sign = NULL;
        const int i1 = task_had_batch_end(f, tasks, i0, nt, &hb, &sign, &nk, &rep, &hd);
        const int K = tasks[i0].m->in;
        if (gpu_had_q8 && hb != 0) {
            const int qs128 = K / QK_PTQ1_0;
            if (lfm_gpu_hadamard_f16_q8(e->gpu, ha_in, ld_in, e->qa, qs128,
                                        sign, K, hb, nk, rep, hd, f->n) != 0)
                return -1;
            if (lfm_gpu_mm_async(e->gpu, tasks + i0, i1 - i0, e->qa, qs128, f->n) != 0)
                return -1;
            i0 = i1;
            continue;
        }
        const void *act = ha_in;
        int ld_act = ld_in;
        if (hb != 0) {
            void *scratch = (ha_in == e->hb) ? e->ha : e->hb;
            if (lfm_gpu_hadamard_f16(e->gpu, ha_in, ld_in, scratch, K, sign, K, hb, nk, rep, hd, f->n) != 0)
                return -1;
            act = scratch;
            ld_act = K;
        }
        int rc = gpu_sys_f16
                     ? lfm_gpu_mm_f16_async(e->gpu, tasks + i0, i1 - i0, act, ld_act, f->n)
                     : lfm_gpu_mm_q_f16_async(e->gpu, tasks + i0, i1 - i0, act, ld_act, f->n);
        if (rc != 0) return -1;
        i0 = i1;
    }
    return 0;
}

static int gpu_tasks_match_had128(const fw_t *f, const mm_task *tasks, int nt, const int8_t *qa_sign) {
    for (int i = 0; i < nt; i++) {
        int hb = 0, nk = 0, rep = 0, hd = 0;
        const int8_t *sign = NULL;
        task_had_params(f, tasks[i].m, &hb, &sign, &nk, &rep, &hd);
        if (hb != 128 || sign != qa_sign || rep > 1) return 0;
    }
    return 1;
}


static int ensure_q4_buf(lfm_engine *e, size_t need_bytes) {
    if (need_bytes <= e->q4_buf_bytes && e->q4_buf) return 0;
    size_t alloc_b = (need_bytes + 4095u) & ~(size_t)4095u;
    if (e->gpu) {
        int is_gpu = 0;
        float *nb = lfm_gpu_alloc_host(alloc_b, 4096, &is_gpu);
        if (!nb) return -1;
        lfm_gpu_free_host(e->q4_buf, e->q4_buf_is_gpu);
        e->q4_buf = nb;
        e->q4_buf_bytes = alloc_b;
        e->q4_buf_is_gpu = is_gpu;
        return 0;
    }
    float *nb = realloc(e->q4_buf, alloc_b);
    if (!nb) return -1;
    e->q4_buf = nb;
    e->q4_buf_bytes = alloc_b;
    e->q4_buf_is_gpu = 0;
    return 0;
}

static int q4_moe_type_ok(int type) {
    return type == GT_IQ4_XS || type == GT_Q4_K || type == GT_Q5_K ||
           type == GT_IQ4_NL || type == GT_Q4_0 || type == GT_Q4_1 || type == GT_Q8_0;
}

static int q4_moe_grouped_type_ok(int type) {
    return type == GT_IQ4_XS || type == GT_IQ4_NL ||
           type == GT_Q4_K || type == GT_Q4_1 || type == GT_Q8_0;
}

static void q4_exp_rp_sizes(int type, int in_dim, int out_dim, size_t *qs_b, size_t *d_b) {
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

static void q4_repack_expert(int type, const uint8_t *src, int in_dim, int out_dim, uint8_t *qs, uint16_t *d) {
    const int nb = in_dim / QK;
    switch (type) {
    case GT_Q8_0:   repack_q8_0((const block_q8_0 *)src, nb, out_dim, qs, d);     break;
    case GT_Q4_1:   repack_q4_1((const block_q4_1 *)src, nb, out_dim, qs, d);     break;
    case GT_Q4_K:   repack_q4_K((const block_q4_K *)src, nb, out_dim, qs, d);     break;
    case GT_Q5_K:   repack_q5_K((const block_q5_K *)src, nb, out_dim, qs, d);     break;
    case GT_IQ4_XS: repack_iq4_xs((const block_iq4_xs *)src, nb, out_dim, qs, d); break;
    case GT_IQ4_NL:
    default:        repack_q4_0((const block_q4_0 *)src, nb, out_dim, qs, d);     break;
    }
}

typedef struct {
    const qexps *ge, *ue, *de;
    const int32_t *active_exps;
    int ai_start, n_batch, E, FF;
    uint8_t *w_base;
    size_t g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b, exp_stride;
    qmat *qm_g, *qm_u, *qm_d;
    pool *p;
} q4_moe_stage_j_t;

static void q4_moe_stage_job(void *c, int tid, int nth) {
    (void)tid; (void)nth;
    q4_moe_stage_j_t *j = c;
    int lo, hi;
    while (pool_next(j->p, j->n_batch, 1, &lo, &hi)) {
        for (int bi = lo; bi < hi; bi++) {
            int exp_id = j->active_exps[j->ai_start + bi];
            uint8_t *eb = j->w_base + (size_t)bi * j->exp_stride;
            uint8_t  *g_qs = eb;
            uint16_t *g_d  = (uint16_t *)(g_qs + j->g_qs_b);
            uint8_t  *u_qs = (uint8_t *)g_d + j->g_d_b;
            uint16_t *u_d  = (uint16_t *)(u_qs + j->u_qs_b);
            uint8_t  *d_qs = (uint8_t *)u_d + j->u_d_b;
            uint16_t *d_d  = (uint16_t *)(d_qs + j->d_qs_b);

            const uint8_t *g_src = (const uint8_t *)j->ge->w + (size_t)exp_id * j->ge->expert_bytes;
            const uint8_t *u_src = (const uint8_t *)j->ue->w + (size_t)exp_id * j->ue->expert_bytes;
            const uint8_t *d_src = (const uint8_t *)j->de->w + (size_t)exp_id * j->de->expert_bytes;
            q4_repack_expert(j->ge->type, g_src, j->E,  j->FF, g_qs, g_d);
            q4_repack_expert(j->ue->type, u_src, j->E,  j->FF, u_qs, u_d);
            q4_repack_expert(j->de->type, d_src, j->FF, j->E,  d_qs, d_d);

            j->qm_g[bi] = (qmat){ NULL, g_qs, g_d, NULL, j->E,  j->FF, j->ge->type, NULL, 0 };
            j->qm_u[bi] = (qmat){ NULL, u_qs, u_d, NULL, j->E,  j->FF, j->ue->type, NULL, 0 };
            j->qm_d[bi] = (qmat){ NULL, d_qs, d_d, NULL, j->FF, j->E,  j->de->type, NULL, 0 };
        }
    }
}

typedef struct {
    int cnt[4];
    int off[4];
    int total;
} q4_moe_tiers_t;

static inline int q4_moe_max_tile_m(int t0, int t1, int t2) {
    int m = 32;
    int ts[3] = { t0, t1, t2 };
    for (int i = 0; i < 3; i++) {
        int ti = ts[i];
        int cap = (ti == GT_Q4_1 || ti == GT_Q4_K || ti == GT_IQ4_XS || ti == GT_IQ4_NL) ? 32 : 16;
        if (cap < m) m = cap;
    }
    return m;
}

static inline int q4_moe_tier_idx(int rem, int max_tile_m) {
    if (max_tile_m >= 64 && rem > 32) return 3;
    if (max_tile_m >= 32 && rem > 16) return 2;
    if (max_tile_m >= 16 && rem > 8)  return 1;
    return 0;
}

static void q4_moe_build_tiles(const int32_t *active_exps, const int32_t *exp_cnt,
                                 int ai, int n_batch, int max_tile_m,
                                 int32_t *tiles_out, int32_t *n_tiles_out, q4_moe_tiers_t *tiers_out) {
    static const int tier_m[4] = { 8, 16, 32, 64 };
    q4_moe_tiers_t tr = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, 0 };
    for (int bi = 0; bi < n_batch; bi++) {
        int cnt = exp_cnt[active_exps[ai + bi]];
        for (int pos = 0; pos < cnt; ) {
            int ti = q4_moe_tier_idx(cnt - pos, max_tile_m);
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
            int ti = q4_moe_tier_idx(cnt - pos, max_tile_m);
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

static int q4_moe_prepare_batch(lfm_engine *e, const qexps *ge, const qexps *ue, const qexps *de,
                                const int32_t *active_exps, const int32_t *exp_cnt,
                                const int32_t *exp_off, const int *pair_list,
                                int n, int K, int E, int FF,
                                int ai, int n_batch, int max_tile_m,
                                size_t g_qs_b, size_t g_d_b, size_t u_qs_b, size_t u_d_b,
                                size_t d_qs_b, size_t d_d_b, size_t exp_stride,
                                uint8_t *w_base, qmat *qm_g, qmat *qm_u, qmat *qm_d,
                                int32_t *tok_batch_slot, int32_t *pair_src_tok,
                                int32_t *tiles_out, int32_t *n_tiles_out, q4_moe_tiers_t *tiers_out) {
    const int pr = e->prof_on;
    double t0 = pr ? prof_now() : 0.0;
    q4_moe_stage_j_t sj = {
        ge, ue, de, active_exps, ai, n_batch, E, FF,
        w_base, g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b, exp_stride,
        qm_g, qm_u, qm_d, e->pool
    };
    pool_run(e->pool, q4_moe_stage_job, &sj);
    double t1 = pr ? prof_now() : 0.0;
    memset(tok_batch_slot, -1, (size_t)n * K * sizeof(int32_t));
    int pair_off = 0;
    for (int bi = 0; bi < n_batch; bi++) {
        int exp_id = active_exps[ai + bi];
        int base = exp_off[exp_id], cnt = exp_cnt[exp_id];
        for (int j = 0; j < cnt; j++) {
            int pk = pair_list[base + j];
            int slot_idx = pair_off + j;
            tok_batch_slot[pk] = slot_idx;
            pair_src_tok[slot_idx] = pk / K;
        }
        pair_off += cnt;
    }
    if (tiles_out) {
        q4_moe_build_tiles(active_exps, exp_cnt, ai, n_batch, max_tile_m,
                           tiles_out, n_tiles_out, tiers_out);
    } else if (tiers_out) {
        memset(tiers_out, 0, sizeof(*tiers_out));
    }
    double t2 = pr ? prof_now() : 0.0;
    if (pr) {
        e->ink_moe_prof.repack += t1 - t0;
        e->ink_moe_prof.act_pack += t2 - t1;
    }
    return tiers_out ? tiers_out->total : 0;
}

int qwen4_moe_gpu(fw_t *f, const float *cur, float *out, const int32_t *ids, const float *weights, int ha_ready) {
    lfm_engine *e = f->e;
    const lfm_config *c = f->c;
    const lfm_layer *L = f->L;
    const qexps *ge = &L->ffn_gate_exps;
    const qexps *ue = &L->ffn_up_exps;
    const qexps *de = &L->ffn_down_exps;
    const int n = f->n, E = c->n_embd, FF = c->n_ff_exp, n_exp = c->n_expert, K = c->n_expert_used;
    if (n_exp > 512 || !q4_moe_type_ok(ge->type) || !q4_moe_type_ok(ue->type) || !q4_moe_type_ok(de->type))
        return -1;

    if (!e->moe_stage) {
        e->moe_stage = lfm_gpu_alloc_host(INK_MOE_STAGE_BYTES, 4096, &e->moe_stage_is_gpu);
        if (e->moe_stage) e->moe_stage_bytes = INK_MOE_STAGE_BYTES;
    }
    if (!e->moe_stage || !e->moe_stage_is_gpu) return -1;

    int32_t exp_cnt[512] = { 0 }, exp_off[512] = { 0 }, exp_cur[512] = { 0 }, active_exps[512];
    int n_active = 0;
    for (int pk = 0; pk < n * K; pk++) exp_cnt[ids[pk]]++;
    int off = 0;
    for (int e_id = 0; e_id < n_exp; e_id++) {
        exp_off[e_id] = off;
        exp_cur[e_id] = off;
        off += exp_cnt[e_id];
        if (exp_cnt[e_id] > 0) active_exps[n_active++] = e_id;
    }
    if (n_active == 0) { memset(out, 0, (size_t)n * E * sizeof(float)); return 0; }

    int *pair_list = malloc((size_t)n * K * sizeof(int));
    if (!pair_list) return -1;
    for (int pk = 0; pk < n * K; pk++) {
        int e_id = ids[pk];
        pair_list[exp_cur[e_id]++] = pk;
    }

    const int use_grouped = q4_moe_grouped_type_ok(ge->type) &&
                            q4_moe_grouped_type_ok(ue->type) &&
                            q4_moe_grouped_type_ok(de->type);
    const int use_grouped_gu_silu = use_grouped &&
                                    (ge->type == GT_IQ4_XS || ge->type == GT_IQ4_NL) &&
                                    (ue->type == GT_IQ4_XS || ue->type == GT_IQ4_NL);

    int max_batch_pairs = n * K < 4096 ? n * K : 4096;
    if (max_batch_pairs < n) max_batch_pairs = n;

    size_t in_bytes, curf16_bytes, g_out_bytes, h_bytes, dn_bytes, w_bytes, slot_bytes, psrc_bytes, tiles_bytes, ntiles_bytes, scratch_bytes;
    for (;;) {
        int max_tiles_batch = max_batch_pairs / 8 + 256;
        in_bytes     = ((size_t)max_batch_pairs * E * sizeof(uint16_t) + 63u) & ~(size_t)63u;
        curf16_bytes = (ha_ready && e->ha_is_gpu) ? 0u : (((size_t)n * E * sizeof(uint16_t) + 63u) & ~(size_t)63u);
        g_out_bytes  = use_grouped_gu_silu ? 0u : (((size_t)max_batch_pairs * FF * sizeof(float) + 63u) & ~(size_t)63u);
        h_bytes      = ((size_t)max_batch_pairs * FF * sizeof(uint16_t) + 63u) & ~(size_t)63u;
        dn_bytes     = ((size_t)max_batch_pairs * E * sizeof(float) + 63u) & ~(size_t)63u;
        w_bytes      = ((size_t)n * K * sizeof(float) + 63u) & ~(size_t)63u;
        slot_bytes   = ((size_t)n * K * sizeof(int32_t) + 4095u) & ~(size_t)4095u;
        psrc_bytes   = ((size_t)max_batch_pairs * sizeof(int32_t) + 63u) & ~(size_t)63u;
        tiles_bytes  = ((size_t)max_tiles_batch * 4 * sizeof(int32_t) + 63u) & ~(size_t)63u;
        ntiles_bytes = 64u;
        scratch_bytes = 2 * in_bytes + curf16_bytes + 2 * g_out_bytes + h_bytes + dn_bytes +
                        w_bytes + 2 * slot_bytes + 2 * psrc_bytes + 2 * tiles_bytes + 2 * ntiles_bytes;
        if (scratch_bytes <= e->moe_stage_bytes / 2 || max_batch_pairs <= 1024 || max_batch_pairs <= n) break;
        max_batch_pairs = n > 1024 ? n : 1024;
    }
    if (scratch_bytes >= e->moe_stage_bytes) { free(pair_list); return -1; }

    uint8_t *p = (uint8_t *)e->moe_stage;
    uint16_t *moe_in_f16[2];
    moe_in_f16[0]    = (uint16_t *)p; p += in_bytes;
    moe_in_f16[1]    = (uint16_t *)p; p += in_bytes;
    uint16_t *cur_f16 = curf16_bytes ? (uint16_t *)p : (uint16_t *)e->ha; p += curf16_bytes;
    float *moe_g_out = (float *)p;    p += g_out_bytes;
    float *moe_u_out = (float *)p;    p += g_out_bytes;
    uint16_t *moe_h_f16 = (uint16_t *)p; p += h_bytes;
    float *moe_dn_out = (float *)p;   p += dn_bytes;
    float *weights_usm = (float *)p;  p += w_bytes;
    int32_t *tok_batch_slot[2];
    tok_batch_slot[0] = (int32_t *)p; p += slot_bytes;
    tok_batch_slot[1] = (int32_t *)p; p += slot_bytes;
    int32_t *pair_src_tok[2];
    pair_src_tok[0]   = (int32_t *)p; p += psrc_bytes;
    pair_src_tok[1]   = (int32_t *)p; p += psrc_bytes;
    int32_t *tiles[2] = { (int32_t *)p, (int32_t *)(p + tiles_bytes) };
    p += 2 * tiles_bytes;
    int32_t *n_tiles_ptr[2] = { (int32_t *)p, (int32_t *)(p + ntiles_bytes) };
    p += 2 * ntiles_bytes;

    size_t w_cap_half = ((e->moe_stage_bytes - scratch_bytes) / 2u) & ~(size_t)63u;
    uint8_t *w_base[2] = { p, p + w_cap_half };

    memcpy(weights_usm, weights, (size_t)n * K * sizeof(float));
    if (!(ha_ready && e->ha_is_gpu)) {
        for (int i = 0; i < n * E; i++) cur_f16[i] = lf_f32_to_f16(cur[i]);
    }

    size_t g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b;
    q4_exp_rp_sizes(ge->type, E,  FF, &g_qs_b, &g_d_b);
    q4_exp_rp_sizes(ue->type, E,  FF, &u_qs_b, &u_d_b);
    q4_exp_rp_sizes(de->type, FF, E,  &d_qs_b, &d_d_b);
    size_t exp_stride = (g_qs_b + g_d_b + u_qs_b + u_d_b + d_qs_b + d_d_b + 63u) & ~(size_t)63u;
    int max_exps_batch = (int)(w_cap_half / exp_stride);
    if (max_exps_batch > 256) max_exps_batch = 256;
    if (max_exps_batch < 1) { free(pair_list); return -1; }

    int b_ai[512], b_end[512], b_pairs[512], n_batches = 0;
    for (int ai = 0; ai < n_active; ) {
        int ai_end = ai, batch_pairs = 0;
        int cap_exps = (n_batches == 0 && n_active > 32 && max_exps_batch > 16) ? 16 : max_exps_batch;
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

    const int pr = e->prof_on;
    if (pr) {
        e->ink_moe_prof.calls++;
        e->ink_moe_prof.n_exps += n_active;
        e->ink_moe_prof.n_batches += n_batches;
    }

    static const int tier_m[4] = { 8, 16, 32, 64 };
    const int max_tile_m = q4_moe_max_tile_m(ge->type, ue->type, de->type);
    qmat qm_g[2][256], qm_u[2][256], qm_d[2][256];
    q4_moe_tiers_t tiers_slot[2];
    q4_moe_prepare_batch(e, ge, ue, de, active_exps, exp_cnt, exp_off, pair_list,
                         n, K, E, FF, b_ai[0], b_end[0] - b_ai[0], max_tile_m,
                         g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b, exp_stride,
                         w_base[0], qm_g[0], qm_u[0], qm_d[0],
                         tok_batch_slot[0], pair_src_tok[0],
                         use_grouped ? tiles[0] : NULL,
                         use_grouped ? n_tiles_ptr[0] : NULL,
                         &tiers_slot[0]);

    for (int b = 0; b < n_batches; b++) {
        int slot = b & 1;
        int ai = b_ai[b], n_batch = b_end[b] - ai, batch_pairs = b_pairs[b];
        double tg0 = pr ? prof_now() : 0.0;
        if (lfm_gpu_ink_moe_scatter_in_f16_h(e->gpu, cur_f16, pair_src_tok[slot],
                                             moe_in_f16[slot], E, batch_pairs) != 0) {
            free(pair_list); return -1;
        }
        if (use_grouped) {
            const q4_moe_tiers_t *tr = &tiers_slot[slot];
            const uint8_t *wb = w_base[slot];
            const uint8_t *g_qs = wb;
            const uint16_t *g_d = (const uint16_t *)(g_qs + g_qs_b);
            const uint8_t *u_qs = (const uint8_t *)g_d + g_d_b;
            const uint16_t *u_d = (const uint16_t *)(u_qs + u_qs_b);
            const uint8_t *d_qs = (const uint8_t *)u_d + u_d_b;
            const uint16_t *d_d = (const uint16_t *)(d_qs + d_qs_b);
            if (use_grouped_gu_silu) {
                for (int t = 0; t < 4; t++) {
                    if (tr->cnt[t] <= 0) continue;
                    if (lfm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(e->gpu, g_qs, g_d, u_qs, u_d,
                                                                    (uint64_t)exp_stride, (uint64_t)(exp_stride / sizeof(uint16_t)),
                                                                    moe_h_f16, moe_in_f16[slot],
                                                                    tiles[slot] + (size_t)tr->off[t] * 4,
                                                                    &n_tiles_ptr[slot][t], tr->cnt[t],
                                                                    FF, FF, E, tier_m[t]) != 0) {
                        free(pair_list); return -1;
                    }
                }
                if (lfm_gpu_barrier(e->gpu) != 0) { free(pair_list); return -1; }
            } else {
                for (int t = 0; t < 4; t++) {
                    if (tr->cnt[t] <= 0) continue;
                    if (lfm_gpu_mm_q_f16_grouped_async(e->gpu, ge->type, g_qs, g_d,
                                                       (uint64_t)exp_stride, (uint64_t)(exp_stride / sizeof(uint16_t)),
                                                       moe_g_out, moe_in_f16[slot],
                                                       tiles[slot] + (size_t)tr->off[t] * 4,
                                                       &n_tiles_ptr[slot][t], tr->cnt[t],
                                                       FF, FF, E, tier_m[t]) != 0) {
                        free(pair_list); return -1;
                    }
                    if (lfm_gpu_mm_q_f16_grouped_async(e->gpu, ue->type, u_qs, u_d,
                                                       (uint64_t)exp_stride, (uint64_t)(exp_stride / sizeof(uint16_t)),
                                                       moe_u_out, moe_in_f16[slot],
                                                       tiles[slot] + (size_t)tr->off[t] * 4,
                                                       &n_tiles_ptr[slot][t], tr->cnt[t],
                                                       FF, FF, E, tier_m[t]) != 0) {
                        free(pair_list); return -1;
                    }
                }
                if (lfm_gpu_barrier(e->gpu) != 0) { free(pair_list); return -1; }
                if (lfm_gpu_silu_mul_f16(e->gpu, moe_g_out, FF, moe_u_out, FF, moe_h_f16, FF, batch_pairs, FF) != 0) {
                    free(pair_list); return -1;
                }
            }
            for (int t = 0; t < 4; t++) {
                if (tr->cnt[t] <= 0) continue;
                if (lfm_gpu_mm_q_f16_grouped_async(e->gpu, de->type, d_qs, d_d,
                                                   (uint64_t)exp_stride, (uint64_t)(exp_stride / sizeof(uint16_t)),
                                                   moe_dn_out, moe_h_f16,
                                                   tiles[slot] + (size_t)tr->off[t] * 4,
                                                   &n_tiles_ptr[slot][t], tr->cnt[t],
                                                   E, E, FF, tier_m[t]) != 0) {
                    free(pair_list); return -1;
                }
            }
            if (lfm_gpu_barrier(e->gpu) != 0) { free(pair_list); return -1; }
        } else {
            int pair_off = 0;
            for (int bi = 0; bi < n_batch; bi++) {
                int cnt = exp_cnt[active_exps[ai + bi]];
                mm_task t_gu[2] = {
                    { &qm_g[slot][bi], moe_g_out + (size_t)pair_off * FF, FF },
                    { &qm_u[slot][bi], moe_u_out + (size_t)pair_off * FF, FF }
                };
                if (lfm_gpu_mm_q_f16_nobarrier_async(e->gpu, t_gu, 2, moe_in_f16[slot] + (size_t)pair_off * E, E, cnt) != 0) {
                    free(pair_list); return -1;
                }
                pair_off += cnt;
            }
            if (lfm_gpu_barrier(e->gpu) != 0) { free(pair_list); return -1; }
            if (lfm_gpu_silu_mul_f16(e->gpu, moe_g_out, FF, moe_u_out, FF, moe_h_f16, FF, batch_pairs, FF) != 0) {
                free(pair_list); return -1;
            }
            pair_off = 0;
            for (int bi = 0; bi < n_batch; bi++) {
                int cnt = exp_cnt[active_exps[ai + bi]];
                mm_task t_dn = { &qm_d[slot][bi], moe_dn_out + (size_t)pair_off * E, E };
                if (lfm_gpu_mm_q_f16_nobarrier_async(e->gpu, &t_dn, 1, moe_h_f16 + (size_t)pair_off * FF, FF, cnt) != 0) {
                    free(pair_list); return -1;
                }
                pair_off += cnt;
            }
            if (lfm_gpu_barrier(e->gpu) != 0) { free(pair_list); return -1; }
        }
        if (lfm_gpu_ink_moe_scatter_add(e->gpu, out, moe_dn_out, tok_batch_slot[slot],
                                        weights_usm, n, K, E, b == 0 ? 1 : 0) != 0) {
            free(pair_list); return -1;
        }
        if (b + 1 < n_batches) {
            lfm_gpu_moe_signal(e->gpu, slot);
            int next_slot = (b + 1) & 1;
            if (b >= 1 && lfm_gpu_moe_wait(e->gpu, next_slot) != 0) {
                free(pair_list); return -1;
            }
            if (pr) e->ink_moe_prof.gpu_moe += prof_now() - tg0;
            int nb_next = b_end[b + 1] - b_ai[b + 1];
            q4_moe_prepare_batch(
                e, ge, ue, de, active_exps, exp_cnt, exp_off, pair_list,
                n, K, E, FF, b_ai[b + 1], nb_next, max_tile_m,
                g_qs_b, g_d_b, u_qs_b, u_d_b, d_qs_b, d_d_b, exp_stride,
                w_base[next_slot], qm_g[next_slot], qm_u[next_slot], qm_d[next_slot],
                tok_batch_slot[next_slot], pair_src_tok[next_slot],
                use_grouped ? tiles[next_slot] : NULL,
                use_grouped ? n_tiles_ptr[next_slot] : NULL,
                &tiers_slot[next_slot]);
        } else {
            if (lfm_gpu_sync(e->gpu) != 0) { free(pair_list); return -1; }
            if (pr) e->ink_moe_prof.gpu_moe += prof_now() - tg0;
        }
    }

    free(pair_list);
    return 0;
}

int run_q4_hc_mix_gpu(fw_t *f, const float *res_hc, const float *w_norm,
                             const qmat *w_di, const qmat *w_dn, const qmat *w_ij, const qmat *w_up,
                             float *mixed_out, void *ha_out, float *inject_out, float *ws) {
    lfm_engine *e = f->e; const lfm_config *c = f->c;
    const int n = f->n, E = c->n_embd, hc = c->hc_count, hc_dim = hc * E, lr = c->hc_low_rank;
    const float inv_hc = 1.0f / (float)hc;
    float *xn    = ws;
    float *lo_ij = xn + (size_t)n * hc_dim;
    float *gate  = lo_ij + (size_t)n * (lr + hc);

    if (lfm_gpu_q4_hc_norm_f16(e->gpu, res_hc, w_norm, xn, e->ha, n, E, hc, c->eps) != 0)
        return -1;
    if (w_di && w_di->w) {
        mm_task t1[] = { { w_di, lo_ij, lr + hc } };
        if (lfm_gpu_mm_q_f16_async(e->gpu, t1, 1, e->ha, hc_dim, n) != 0) return -1;
        if (lfm_gpu_q4_hc_silu_split_f16(e->gpu, lo_ij, lr + hc, e->ha, inject_out, n, lr, hc, inv_hc) != 0)
            return -1;
    } else {
        mm_task t1[2];
        int nt1 = 0;
        t1[nt1++] = (mm_task){ w_dn, lo_ij, lr };
        if (w_ij && w_ij->w && inject_out) t1[nt1++] = (mm_task){ w_ij, inject_out, hc };
        if (lfm_gpu_mm_q_f16_async(e->gpu, t1, nt1, e->ha, hc_dim, n) != 0) return -1;
        if (lfm_gpu_q4_hc_silu_split_f16(e->gpu, lo_ij, lr, e->ha,
                                         (w_ij && w_ij->w) ? inject_out : NULL, n, lr, hc, inv_hc) != 0)
            return -1;
    }
    mm_task t2[] = { { w_up, gate, hc_dim } };
    if (lfm_gpu_mm_q_f16_async(e->gpu, t2, 1, e->ha, lr, n) != 0) return -1;
    return lfm_gpu_q4_hc_mix_out(e->gpu, xn, gate, mixed_out, ha_out, n, E, hc, inv_hc);
}

static int run_q4_gdn_gpu_ex(fw_t *f, const float *cur, float *block_out, int ha_ready, int sync) {
    lfm_engine *e = f->e; const lfm_config *c = f->c; const lfm_layer *L = f->L;
    const int n = f->n, E = c->n_embd, l = f->layer;
    const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
    const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];
    if (!ha_ready && lfm_gpu_quant_f16(e->gpu, cur, E, e->ha, E, n, E) != 0) return -1;

    float *dec = b3, *bet = b3 + (size_t)n * Hv, *ba = bet + (size_t)n * Hv;
    int ld_qkv = CC, ld_z = DI;
    const float *z_ptr = b1;
    if (L->attn_qkv_gate.w) {
        mm_task t1[2]; int nt1 = 0;
        t1[nt1++] = (mm_task){ &L->attn_qkv_gate, b0, CC + DI };
        if (L->ssm_beta_alpha.w) t1[nt1++] = (mm_task){ &L->ssm_beta_alpha, ba, 2 * Hv };
        if (lfm_gpu_mm_q_f16_async(e->gpu, t1, nt1, e->ha, E, n) != 0) return -1;
        ld_qkv = CC + DI;
        z_ptr = b0 + CC;
        ld_z = CC + DI;
    } else {
        mm_task t1[3] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
        int nt1 = 2;
        if (L->ssm_beta_alpha.w) t1[nt1++] = (mm_task){ &L->ssm_beta_alpha, ba, 2 * Hv };
        if (lfm_gpu_mm_q_f16_async(e->gpu, t1, nt1, e->ha, E, n) != 0) return -1;
    }
    if (L->ssm_beta_alpha.w) {
        if (lfm_gpu_gdn_prep_beta_alpha_proj(e->gpu, ba, L->ssm_dt, L->ssm_a, dec, bet, n, Hv) != 0)
            return -1;
    } else {
        if (lfm_gpu_gdn_prep_alpha_beta(e->gpu, e->ha, E, L->ssm_alpha, L->ssm_beta,
                                        L->ssm_dt, L->ssm_a, dec, bet, n, E, Hv) != 0)
            return -1;
    }
    const int gi = f->s->gdn_idx[l];
    float *g_conv = f->s->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
    float *g_st   = f->s->gdn + (size_t)gi * Hv * S * S;
    if (lfm_gpu_gdn_conv_silu(e->gpu, b0, ld_qkv, g_conv, L->conv_t, n, CC, c->conv_k) != 0) return -1;
    if (lfm_gpu_gdn_l2_norm_qk(e->gpu, b0, ld_qkv, n, Hk, S, c->eps, 1.0f / sqrtf((float)S)) != 0) return -1;
    if (lfm_gpu_gdn_recurrence(e->gpu, b0, ld_qkv, b0 + Hk * S, ld_qkv, b0 + 2 * Hk * S, ld_qkv,
                               dec, bet, g_st, b2, DI, n, Hk, Hv, S) != 0) return -1;
    if (lfm_gpu_gdn_norm_gate_ex(e->gpu, b2, DI, z_ptr, ld_z, L->ssm_norm,
                                 e->ha, DI, NULL, 0, NULL, 0, n, Hv, S, c->eps, c->gdn_sigmoid_gate) != 0)
        return -1;
    mm_task t2[] = { { &L->out_proj, block_out, E } };
    if (lfm_gpu_mm_q_f16_async(e->gpu, t2, 1, e->ha, DI, n) != 0) return -1;
    return sync ? lfm_gpu_sync(e->gpu) : 0;
}

int run_q4_gdn_gpu(fw_t *f, const float *cur, float *block_out) {
    return run_q4_gdn_gpu_ex(f, cur, block_out, 0, 1);
}

static int run_q4_attn_dense_gpu_ex(fw_t *f, const float *cur, float *block_out, float *ws,
                                    int ha_ready, int sync, int *pending_out) {
    lfm_engine *e = f->e; const lfm_config *c = f->c; const lfm_layer *L = f->L;
    const int n = f->n, E = c->n_embd, l = f->layer;
    const int kv_l = lfm_layer_kv_head(c, l), d_l = lfm_layer_head_dim(c, l);
    const int hd_l = c->n_head * d_l, kvd_l = kv_l * d_l;
    const int q_mult = c->q_gate[l] ? 2 : 1;
    const int a = f->s->attn_idx[l];
    const int has_idx_k = (c->indexer_kpool > 0 && L->index_k_proj.w && f->s->idx_k_raw && f->s->idx_k_pool);
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];

    if (!ha_ready && lfm_gpu_quant_f16(e->gpu, cur, E, e->ha, E, n, E) != 0) return -1;
    mm_task t1[4] = {
        { &L->q, b0, q_mult * hd_l },
        { &L->k, b1, kvd_l },
        { &L->v, b2, kvd_l }
    };
    int nt1 = 3;
    if (has_idx_k) t1[nt1++] = (mm_task){ &L->index_k_proj, ws, c->indexer_head_dim };
    if (lfm_gpu_mm_q_f16_async(e->gpu, t1, nt1, e->ha, E, n) != 0) return -1;

    float *q_ptr = b0;
    const float *g_in = NULL;
    int ld_gate = c->n_head;
    if (c->q_gate[l]) {
        if (lfm_gpu_split_q_gate(e->gpu, b0, 2 * hd_l, b3, hd_l, n, c->n_head, d_l) != 0) return -1;
        q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
    }
    const int r_dim = c->rope_dim > 0 ? c->rope_dim : d_l;
    if (lfm_gpu_attn_qk_prep_rope(e->gpu, q_ptr, hd_l, b1, kvd_l, b2, kvd_l, L->q_norm, L->k_norm,
                                  e->inv_freq_f32, f->s->kc[a], f->s->vc[a],
                                  f->pos0, c->window[l], f->s->cap_a[a],
                                  n, c->n_head, kv_l, d_l, c->eps, c->v_norm, r_dim) != 0)
        return -1;
    float sc = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)d_l);
    if (lfm_gpu_attn_flash(e->gpu, q_ptr, hd_l, f->s->kc[a], f->s->vc[a], g_in, ld_gate,
                           NULL, hd_l, e->ha, f->pos0, c->window[l], f->s->cap_a[a], sc,
                           n, c->n_head, kv_l, d_l) != 0)
        return -1;
    mm_task t2[] = { { &L->o, block_out, E } };
    if (lfm_gpu_mm_q_f16_async(e->gpu, t2, 1, e->ha, hd_l, n) != 0) return -1;
    int idx_k_cpu_fallback = 0;
    if (has_idx_k) {
        const int idx_gpu_ok = f->s->idx_k_raw_is_gpu && f->s->idx_k_pool_is_gpu &&
                               f->s->idx_k_raw_is_gpu[a] && f->s->idx_k_pool_is_gpu[a] &&
                               L->index_k_norm && e->inv_freq_f32;
        if (!idx_gpu_ok ||
            lfm_gpu_q4_qsa_update_kpool(e->gpu, ws, f->s->idx_k_raw[a], f->s->idx_k_pool[a],
                                        L->index_k_norm, e->inv_freq_f32,
                                        f->pos0, n, c->indexer_kpool, c->indexer_head_dim,
                                        r_dim, c->eps) != 0) {
            idx_k_cpu_fallback = 1;
        }
    }
    if (sync || idx_k_cpu_fallback) {
        if (lfm_gpu_sync(e->gpu) != 0) return -1;
        if (idx_k_cpu_fallback) ops_q4_qsa_update_kpool(f, a, ws);
        if (pending_out) *pending_out = 0;
    } else if (pending_out) {
        *pending_out = 1;
    }
    return 0;
}

int run_q4_attn_dense_gpu(fw_t *f, const float *cur, float *block_out, float *ws) {
    return run_q4_attn_dense_gpu_ex(f, cur, block_out, ws, 0, 1, NULL);
}

static int q4_gpu_sync_abort(lfm_gpu *g, const fw_t *f) {
    const volatile sig_atomic_t *af =
        (f->s && f->s->abort_flag &&
         ((f->n > 1 && !f->conv_snaps) ? *f->s->abort_flag != 0 : *f->s->abort_flag >= 2))
            ? f->s->abort_flag : NULL;
    int rc = lfm_gpu_sync_cb(g, NULL, NULL, af);
    return rc == -2 ? -3 : rc;
}

static int run_chunk_qwen4exp(fw_t *f, const int32_t *tok, const float *embd, float *logits) {
    lfm_engine *e = f->e; const lfm_model *m = f->m; const lfm_config *c = f->c;
    const int n = f->n, E = c->n_embd, hc = c->hc_count, hc_dim = hc * E;

    const int ple_in = c->ple_n_heads * c->ple_dim;
    const size_t ws_hc  = (size_t)n * (2 * hc_dim + c->hc_low_rank + hc);
    const size_t ws_ple = (size_t)n * (ple_in + 4 * hc_dim + E);
    const size_t ws_qsa = (size_t)n * (c->indexer_n_head * c->indexer_head_dim + c->indexer_head_dim)
                        + (size_t)(f->pos0 + n + 64) * 3;
    const size_t ws_moe = (size_t)n * (c->n_expert + c->n_expert_used * 2 + 2 * c->n_ff_shared + E)
                        + (size_t)n * c->n_expert_used * (size_t)(c->n_ff_exp / QK + 1) * ((sizeof(block_q8) + 3) / 4)
                        + (e->fp16 ? (size_t)n * c->n_expert_used * c->n_ff_exp : (size_t)c->n_ff_exp);
    size_t ws_max = ws_hc;
    if (ws_ple > ws_max) ws_max = ws_ple;
    if (ws_qsa > ws_max) ws_max = ws_qsa;
    if (ws_moe > ws_max) ws_max = ws_moe;
    const size_t need_floats = (size_t)n * (hc_dim + E + E + hc) + ws_max;
    const size_t need_bytes = need_floats * sizeof(float);
    if (ensure_q4_buf(e, need_bytes) != 0) return -1;
    float *res_hc    = e->q4_buf;
    float *cur       = res_hc + (size_t)n * hc_dim;
    float *block_out = cur + (size_t)n * E;
    float *inject    = block_out + (size_t)n * E;
    float *ws        = inject + (size_t)n * hc;
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];

    if (f->s->tok_hist && tok) {
        for (int t = 0; t < n; t++) f->s->tok_hist[f->pos0 + t] = tok[t];
    }
    if (embd) memcpy(e->x, embd, (size_t)n * E * sizeof(float));
    else      ops_embed(f, tok);

    for (int t = 0; t < n; t++) {
        const float *xp = e->x + (size_t)t * E;
        for (int s = 0; s < hc; s++)
            memcpy(res_hc + ((size_t)t * hc + s) * E, xp, (size_t)E * sizeof(float));
    }

    const int pr = e->prof_on, pm = n > 1 ? 1 : 0;
    const int gpu_q4 = lfm_engine_gpu_active(e) && e->act_f16 && !e->fp16 &&
                       e->ha_is_gpu && e->q4_buf_is_gpu && !fw_had_block(f) &&
                       (e->gpu_mode == 2 || n >= e->gpu_min_n);
    pool_set_spin(e->pool, !gpu_q4);
    if (gpu_q4) pool_park(e->pool);
    int gpu_pending = 0;
    double pt = pr ? prof_now() : 0.0;
#define Q4PT(fld) do { if (pr) { double _n = prof_now(); e->q4_prof[pm].fld += _n - pt; pt = _n; } } while (0)

    for (int l = 0; l < c->n_layer; l++) {
        if (f->s && f->s->abort_flag &&
            (*f->s->abort_flag >= 2 || (f->n > 1 && !f->conv_snaps && *f->s->abort_flag))) {
            if (gpu_pending) (void)q4_gpu_sync_abort(e->gpu, f);
            return -3;
        }
        const lfm_layer *L = &m->layer[l];
        f->L = L; f->layer = l;

        if (l == c->ple_layer) {
            if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
            if (pr) pt = prof_now();
            ops_q4_ple(f, tok, res_hc, ws);
            Q4PT(ple);
        }

        if (pr) pt = prof_now();
        int hc_attn_gpu_ok = 0;
        if (gpu_q4 &&
            run_q4_hc_mix_gpu(f, res_hc, L->hc_attn_norm,
                              &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                              cur, e->ha, inject, ws) == 0) {
            gpu_pending = 1;
            hc_attn_gpu_ok = 1;
        } else {
            if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
            ops_q4_hc_mix(f, res_hc, L->hc_attn_norm,
                          &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                          cur, inject, ws);
        }
        Q4PT(hc);

        if (c->kind[l] == L_GDN) {
            if (gpu_q4 && !f->conv_snaps && f->s->gdn_is_gpu &&
                run_q4_gdn_gpu_ex(f, cur, block_out, hc_attn_gpu_ok, 0) == 0) {
                gpu_pending = 1;
                Q4PT(gdn);
            } else {
                if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
                const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
                const int Hv = c->ssm_dt_rank, S = c->ssm_d_state;
                ops_quant(f, cur, E, E);
                if (L->attn_qkv_gate.w) {
                    mm_task t1[] = { { &L->attn_qkv_gate, b0, CC + DI } };
                    ops_mm(f, t1, 1);
                    for (int t = 0; t < n; t++) {
                        memcpy(b1 + (size_t)t * DI, b0 + (size_t)t * (CC + DI) + CC, (size_t)DI * sizeof(float));
                        if (t > 0) memmove(b0 + (size_t)t * CC, b0 + (size_t)t * (CC + DI), (size_t)CC * sizeof(float));
                    }
                } else {
                    mm_task t1[] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
                    ops_mm(f, t1, 2);
                }
                float *dec = b3, *bet = b3 + (size_t)n * Hv;
                if (L->ssm_beta_alpha.w) {
                    float *ba = bet + (size_t)n * Hv;
                    mm_task tba[] = { { &L->ssm_beta_alpha, ba, 2 * Hv } };
                    ops_mm(f, tba, 1);
                    ops_gdn_prep_beta_alpha_proj(f, ba, dec, bet);
                } else {
                    ops_gdn_prep_from_norm(f, cur, E, dec, bet);
                }
                const int gi = f->s->gdn_idx[l];
                float *g_conv = f->s->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
                float *g_st   = f->s->gdn + (size_t)gi * Hv * S * S;
                ops_gdn_conv_silu_qk(f, b0, g_conv);
                ops_gdn_step(f, b0, dec, bet, g_st, b2);
                ops_gdn_norm_gate(f, b2, b1, b0);
                ops_quant(f, b0, DI, DI);
                mm_task t2[] = { { &L->out_proj, block_out, E } };
                ops_mm(f, t2, 1);
                Q4PT(gdn);
            }
        } else {
            const int a = f->kc_override ? -1 : f->s->attn_idx[l];
            const int attn_gpu_ok = gpu_q4 && !f->conv_snaps && a >= 0 &&
                                    f->s->kc_is_gpu && f->s->vc_is_gpu &&
                                    f->s->kc_is_gpu[a] && f->s->vc_is_gpu[a] &&
                                    !f->kv_readonly && f->s->kv_eb == 2 &&
                                    (c->indexer_kpool == 0 || f->pos0 + n <= c->indexer_top_k);
            if (attn_gpu_ok &&
                run_q4_attn_dense_gpu_ex(f, cur, block_out, ws, hc_attn_gpu_ok, 0, &gpu_pending) == 0) {
                Q4PT(qsa);
            } else {
                if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
                const int kv_l = lfm_layer_kv_head(c, l), d_l = lfm_layer_head_dim(c, l);
                const int hd_l = c->n_head * d_l, kvd_l = kv_l * d_l;
                const int q_mult = c->q_gate[l] ? 2 : 1;
                ops_quant(f, cur, E, E);
                mm_task t1[3] = {
                    { &L->q, b0, q_mult * hd_l },
                    { &L->k, b1, kvd_l },
                    { &L->v, b2, kvd_l }
                };
                ops_mm(f, t1, 3);
                float *q_ptr = b0;
                const float *g_in = NULL;
                int ld_gate = c->n_head;
                if (c->q_gate[l]) {
                    ops_split_q_gate(f, b0, b3, hd_l);
                    q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
                }
                ops_qk_prep(f, q_ptr, b1, b2);
                if (c->indexer_kpool > 0) {
                    ops_q4_qsa_attention(f, cur, q_ptr, g_in, b2, ws);
                } else {
                    ops_attention_ex(f, q_ptr, g_in, ld_gate, b2);
                }
                ops_quant(f, b2, hd_l, hd_l);
                mm_task t2[] = { { &L->o, block_out, E } };
                ops_mm(f, t2, 1);
                Q4PT(qsa);
            }
        }

        if (gpu_q4 && lfm_gpu_q4_hc_combine(e->gpu, res_hc, block_out, inject, n, E, hc) == 0) {
            gpu_pending = 1;
        } else {
            if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
            ops_q4_hc_combine(f, res_hc, block_out, inject);
        }
        int hc_ffn_gpu_ok = 0;
        if (gpu_q4 &&
            run_q4_hc_mix_gpu(f, res_hc, L->hc_ffn_norm,
                              &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                              cur, e->ha, inject, ws) == 0) {
            gpu_pending = 1;
            hc_ffn_gpu_ok = 1;
        } else {
            if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
            ops_q4_hc_mix(f, res_hc, L->hc_ffn_norm,
                          &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                          cur, inject, ws);
        }
        Q4PT(hc);
        if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
        gpu_pending = ops_q4_moe_ex(f, cur, block_out, ws, hc_ffn_gpu_ok, !gpu_q4);
        if (pr) pt = prof_now();
        if (gpu_q4 && lfm_gpu_q4_hc_combine(e->gpu, res_hc, block_out, inject, n, E, hc) == 0) {
            gpu_pending = 1;
        } else {
            if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
            ops_q4_hc_combine(f, res_hc, block_out, inject);
        }
        Q4PT(hc);

        if (f->n > 1 && !f->conv_snaps && f->s && f->s->layer_cb)
            f->s->layer_cb(f->s->layer_cb_user, l + 1, c->n_layer);
    }

    if (f->mtp_h_out) {
        if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
        memcpy(f->mtp_h_out, res_hc, (size_t)n * hc_dim * sizeof(float));
    }
    if (pr) pt = prof_now();
    if (gpu_q4 &&
        run_q4_hc_mix_gpu(f, res_hc, m->hc_head_norm, NULL, &m->hc_head_down, NULL, &m->hc_head_up,
                          e->x, NULL, NULL, ws) == 0) {
        if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3;
        gpu_pending = 0;
    } else {
        if (gpu_pending) { if (q4_gpu_sync_abort(e->gpu, f) != 0) return -3; gpu_pending = 0; }
        ops_q4_hc_mix(f, res_hc, m->hc_head_norm, NULL, &m->hc_head_down, NULL, &m->hc_head_up, e->x, NULL, ws);
    }
    Q4PT(hc);
    if (logits) ops_head(f, logits);
    Q4PT(head);
    if (pr) { e->q4_prof[pm].calls++; e->q4_prof[pm].toks += n; }
#undef Q4PT
    if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) return -3;
    return 0;
}

static int run_chunk(fw_t *f, const int32_t *tok, const float *embd, float *logits) {
    lfm_engine *e = f->e; const lfm_config *c = f->c;
    if (c->arch == ARCH_QWEN4EXP)
        return run_chunk_qwen4exp(f, tok, embd, logits);
    if (c->arch == ARCH_INKLING2 || c->arch == ARCH_INKLING2_LOOP)
        return run_chunk_inkling2(f, tok, embd, logits);
    const int gpu_chunk = lfm_engine_gpu_active(e) && (e->gpu_mode == 2 || f->n >= e->gpu_min_n);
    const int positioned_image = f->s->image_width > 0;
    const int gpu_pipe = !positioned_image && !f->m->had_block && !f->kc_override && !f->kv_readonly && lfm_engine_gpu_active(e) && !e->fp16 &&
                         (e->gpu_mode == 2 || f->n >= e->gpu_min_n) && c->head_dim >= 128 && c->head_dim <= LFM_MAX_HEAD_DIM &&
                         e->gpu_mode >= 1;
    pool_set_spin(e->pool, !gpu_chunk);
    if (gpu_chunk) pool_park(e->pool);
    const int E = c->n_embd, FF = c->n_ff;
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];
    const int pr = e->prof_on, pm = f->n > 1 ? 1 : 0;
    double pt = pr ? prof_now() : 0.0;
#define PT(fld) do { if (pr) { if (gpu_pipe) lfm_gpu_sync(e->gpu); double _n = prof_now(); e->prof[pm].fld += _n - pt; pt = _n; } } while (0)
    if (pr) { e->prof[pm].calls++; e->prof[pm].toks += f->n; }
    if (embd) memcpy(e->x, embd, (size_t)f->n * E * sizeof(float));
    else      ops_embed(f, tok);
    PT(embed);
    const int f16_env_ok = e->gpu_f16_ok;
    const int has_trace = (f->s && f->s->trace_cb != NULL);
    const int had_gpu_ok = !f->m->had_block || (f->m->had_block <= 4096 && f->m->had_sign_is_gpu && e->had_is_gpu);
    const int gpu_n_ok = f->m->had_block ? (e->gpu_mode == 2 || f->n >= e->gpu_min_n) : (f->n >= e->gpu_min_n);
    const int gpu_act_f32 = !positioned_image && !has_trace && e->act_f32 && e->fa_is_gpu && had_gpu_ok &&
                            !f->kc_override && !f->kv_readonly &&
                            lfm_engine_gpu_active(e) && e->gpu_mode >= 1 &&
                            gpu_n_ok && !e->fp16 &&
                            c->head_dim >= 128 && c->head_dim <= LFM_MAX_HEAD_DIM && (E % QK) == 0 && (FF % QK) == 0;
    const int gpu_sys_f16 = !positioned_image && !f->m->had_block && !has_trace && !gpu_act_f32 && !e->act_f16 &&
                            lfm_engine_gpu_active(e) && e->gpu_mode >= 1 && f->m->fp16_b_buf &&
                            f16_env_ok &&
                            f->n >= e->gpu_min_n && f->n >= 32 && !e->fp16 &&
                            c->head_dim >= 128 && c->head_dim <= LFM_MAX_HEAD_DIM && (E % 64) == 0 && (FF % 64) == 0;
    const int gpu_act_f16 = !positioned_image && !has_trace && !gpu_act_f32 && !gpu_sys_f16 && e->act_f16 && had_gpu_ok &&
                            !f->kc_override && !f->kv_readonly &&
                            lfm_engine_gpu_active(e) && e->gpu_mode >= 1 &&
                            gpu_n_ok && !e->fp16 &&
                            c->head_dim >= 128 && c->head_dim <= LFM_MAX_HEAD_DIM && (E % QK) == 0 && (FF % QK) == 0;
    const int gpu_had_q8 = !positioned_image && !has_trace && !gpu_act_f32 && !gpu_sys_f16 && !e->act_f16 &&
                           f->m->had_block && had_gpu_ok && e->qa_is_gpu &&
                           !f->kc_override && !f->kv_readonly &&
                           lfm_engine_gpu_active(e) && e->gpu_mode >= 1 &&
                           gpu_n_ok && !e->fp16 &&
                           c->head_dim >= 128 && c->head_dim <= LFM_MAX_HEAD_DIM && (E % QK) == 0 && (FF % QK) == 0;
    const int gpu_layer_events = (gpu_pipe || gpu_sys_f16 || gpu_act_f16 || gpu_had_q8 || gpu_act_f32) && f->n > 1 && !f->conv_snaps && f->s &&
                                 (f->s->layer_cb || e->gpu_events);
    if (gpu_layer_events) lfm_gpu_events_reset(e->gpu, c->n_layer);
    if (gpu_act_f32) {
        const char *gdn_gpu_env = getenv("LFMX_GDN_GPU");
        const int gdn_on_gpu = (!f->conv_snaps && (!gdn_gpu_env || *gdn_gpu_env != '0'));
        lfm_gpu_rmsnorm_f32(e->gpu, e->x, E, f->m->layer[0].attn_norm, e->fa, E, f->n, E, c->eps);

        for (int l = 0; l < c->n_layer; l++) {
            if (f->s && f->s->abort_flag &&
                (*f->s->abort_flag >= 2 || (f->n > 1 && !f->conv_snaps && *f->s->abort_flag))) {
                lfm_gpu_sync(e->gpu);
                return -3;
            }
            const lfm_layer *L = &f->m->layer[l];
            f->L = L; f->layer = l;
            float *res;
            if (c->kind[l] == L_CONV) {
                mm_task t1[] = { { &L->in_proj, b0, 3 * E } };
                gpu_mm_had_f32(f, t1, 1, e->fa, E);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                float *st = f->s->conv + (size_t)f->s->conv_idx[l] * (c->conv_k - 1) * E;
                lfm_gpu_short_conv_f32(e->gpu, b0, 3 * E, e->fa, E, st, L->conv, f->n, E, c->conv_k);
                if (pr) { lfm_gpu_sync(e->gpu); PT(conv); }
                mm_task t2[] = { { &L->out_proj, b2, E } };
                gpu_mm_had_f32(f, t2, 1, e->fa, E);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                res = b2;
            } else if (c->kind[l] == L_GDN) {
                const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
                const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
                float *dec = b3, *bet = b3 + (size_t)f->n * Hv;
                lfm_gpu_gdn_prep_alpha_beta_f32(e->gpu, e->fa, E, L->ssm_alpha, L->ssm_beta,
                                                L->ssm_dt, L->ssm_a, dec, bet, f->n, E, Hv);
                mm_task t1[] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
                gpu_mm_had_f32(f, t1, 2, e->fa, E);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                const int gi = f->s->gdn_idx[l];
                float *g_conv = f->s->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
                float *g_st   = f->s->gdn + (size_t)gi * Hv * S * S;
                if (gdn_on_gpu) {
                    lfm_gpu_gdn_conv_silu(e->gpu, b0, CC, g_conv, L->conv_t, f->n, CC, c->conv_k);
                    lfm_gpu_gdn_l2_norm_qk(e->gpu, b0, CC, f->n, Hk, S, c->eps, 1.0f / sqrtf((float)S));
                    lfm_gpu_gdn_recurrence(e->gpu, b0, CC, b0 + Hk * S, CC, b0 + 2 * Hk * S, CC,
                                           dec, bet, g_st, b2, DI, f->n, Hk, Hv, S);
                } else {
                    lfm_gpu_sync(e->gpu);
                    ops_gdn_conv_silu_qk(f, b0, g_conv);
                    ops_gdn_step(f, b0, dec, bet, g_st, b2);
                }
                if (pr) { if (gdn_on_gpu) lfm_gpu_sync(e->gpu); PT(conv); }
                lfm_gpu_gdn_norm_gate(e->gpu, b2, DI, b1, DI, L->ssm_norm, NULL, 0, e->fa, DI, NULL, 0, f->n, Hv, S, c->eps);
                mm_task t2[] = { { &L->out_proj, b0, E } };
                gpu_mm_had_f32(f, t2, 1, e->fa, DI);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                res = b0;
            } else {
                const int kv_l = lfm_layer_kv_head(c, l), d_l = lfm_layer_head_dim(c, l);
                const int hd_l = c->n_head * d_l, kvd_l = kv_l * d_l;
                const int q_mult = c->q_gate[l] ? 2 : 1;
                mm_task t1[4];
                int nt1 = 0;
                t1[nt1++] = (mm_task){ &L->q, b0, q_mult * hd_l };
                t1[nt1++] = (mm_task){ &L->k, b1, kvd_l };
                if (L->v.w)    t1[nt1++] = (mm_task){ &L->v, b2, kvd_l };
                if (L->gate.w) t1[nt1++] = (mm_task){ &L->gate, b3, c->n_head };
                gpu_mm_had_f32(f, t1, nt1, e->fa, E);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_attn); }
                int a = f->s->attn_idx[l];
                const float *ifreq = c->window[l] ? e->inv_freq_swa_f32 : e->inv_freq_f32;
                const float *v_in = L->v.w ? b2 : b1;
                float *q_ptr = b0;
                const float *g_in = L->gate.w ? b3 : NULL;
                int ld_gate = c->n_head;
                if (c->q_gate[l]) {
                    lfm_gpu_split_q_gate(e->gpu, b0, 2 * hd_l, b3, hd_l, f->n, c->n_head, d_l);
                    q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
                }
                const int r_dim = c->window[l] ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : d_l)
                                               : (c->rope_dim > 0 ? c->rope_dim : d_l);
                lfm_gpu_attn_qk_prep_rope(e->gpu, q_ptr, hd_l, b1, kvd_l, v_in, kvd_l, L->q_norm, L->k_norm,
                                          ifreq, f->s->kc[a], f->s->vc[a],
                                          f->pos0, c->window[l], f->s->cap_a[a],
                                          f->n, c->n_head, kv_l, d_l, c->eps, c->v_norm, r_dim);
                if (pr) { lfm_gpu_sync(e->gpu); PT(qk_prep); }
                float sc = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)d_l);
                lfm_gpu_attn_flash(e->gpu, q_ptr, hd_l, f->s->kc[a], f->s->vc[a], g_in, ld_gate,
                                   e->fa, hd_l, NULL, f->pos0, c->window[l], f->s->cap_a[a], sc,
                                   f->n, c->n_head, kv_l, d_l);
                if (pr) { lfm_gpu_sync(e->gpu); if (c->window[l]) PT(attn_swa); else PT(attn_glob); }
                mm_task t2[] = { { &L->o, b0, E } };
                gpu_mm_had_f32(f, t2, 1, e->fa, hd_l);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_attn); }
                res = b0;
            }
            const float *post_op_w = L->ffn_norm ? L->post_attn_norm : NULL;
            const float *ffn_in_w  = L->ffn_norm ? L->ffn_norm : L->post_attn_norm;
            lfm_gpu_fused_add_rmsnorm_f32(e->gpu, e->x, E, res, E, post_op_w, ffn_in_w, e->fa, E, f->n, E, c->eps);
            if (pr) { lfm_gpu_sync(e->gpu); PT(postnorm); }

            float *ffn_in = b0;
            if (L->ffn_gate.type == GT_Q4_0 && L->ffn_up.type == GT_Q4_0 &&
                !L->ffn_gate.had_block && !L->ffn_up.had_block) {
                lfm_gpu_mm_q4_f32_gate_up_act_async(e->gpu, &L->ffn_gate, &L->ffn_up,
                                                    e->fa, E, b0, FF, f->n, c->ffn_act);
            } else {
                mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
                gpu_mm_had_f32(f, t3, 2, e->fa, E);
                lfm_gpu_act_mul_f32(e->gpu, b0, FF, b1, FF, b3, FF, f->n, FF, c->ffn_act);
                ffn_in = b3;
            }
            if (pr) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }
            mm_task t4[] = { { &L->ffn_down, b2, E } };
            gpu_mm_had_f32(f, t4, 1, ffn_in, FF);
            if (pr) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }

            const float *next_w = l + 1 < c->n_layer ? f->m->layer[l + 1].attn_norm : f->m->out_norm;
            const float out_scale = L->out_scale ? *L->out_scale : 1.0f;
            lfm_gpu_fused_add_rmsnorm_scale_f32(e->gpu, e->x, E, b2, E, L->post_ffn_norm, next_w, e->fa, E, f->n, E, c->eps, out_scale);
            if (pr) { lfm_gpu_sync(e->gpu); PT(postnorm); }
            if (gpu_layer_events) lfm_gpu_signal_layer(e->gpu, l);
        }
        if (gpu_layer_events && f->s && f->s->layer_cb) {
            if (lfm_gpu_sync_cb(e->gpu, f->s->layer_cb, f->s->layer_cb_user, f->s->abort_flag) != 0)
                return -3;
        } else {
            lfm_gpu_sync(e->gpu);
        }
        PT(mm_ffn);
        if (f->s && f->s->abort_flag &&
            (*f->s->abort_flag >= 2 || (f->n > 1 && !f->conv_snaps && *f->s->abort_flag))) return -3;
        if (logits) { ops_head(f, logits); PT(head); }
        if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) return -3;
        return 0;
    }
    if (gpu_sys_f16 || gpu_act_f16 || gpu_had_q8) {
        const char *gdn_gpu_env = getenv("LFMX_GDN_GPU");
        const int gdn_on_gpu = (!f->conv_snaps && (!gdn_gpu_env || *gdn_gpu_env != '0'));
        int qa_ready = 0;
        const int8_t *qa_sign = NULL;
        if (gpu_had_q8 && f->m->had_block == 128 && c->n_layer > 0 && (E % 128) == 0) {
            const lfm_layer *L0 = &f->m->layer[0];
            const qmat *m0 = (c->kind[0] == L_ATTN) ? &L0->q : &L0->in_proj;
            if (m0->had_block == 128) {
                void *ha0 = (c->kind[0] == L_GDN) ? e->ha : NULL;
                if (lfm_gpu_rmsnorm_f16_had128_q8(e->gpu, e->x, E, L0->attn_norm, ha0, E,
                                                  e->qa, E / QK_PTQ1_0, m0->had_sign,
                                                  f->n, E, c->eps) == 0) {
                    qa_ready = 1;
                    qa_sign = m0->had_sign;
                }
            }
        }
        if (!qa_ready) {
            lfm_gpu_rmsnorm_f16(e->gpu, e->x, E, f->m->layer[0].attn_norm, e->ha, E, f->n, E, c->eps);
        }

        for (int l = 0; l < c->n_layer; l++) {
            if (f->s && f->s->abort_flag &&
                (*f->s->abort_flag >= 2 || (f->n > 1 && !f->conv_snaps && *f->s->abort_flag))) {
                lfm_gpu_sync(e->gpu);
                return -3;
            }
            const lfm_layer *L = &f->m->layer[l];
            f->L = L; f->layer = l;
            float *res;
            if (c->kind[l] == L_CONV) {
                mm_task t1[] = { { &L->in_proj, b0, 3 * E } };
                if (qa_ready && gpu_tasks_match_had128(f, t1, 1, qa_sign))
                    lfm_gpu_mm_async(e->gpu, t1, 1, e->qa, E / QK_PTQ1_0, f->n);
                else
                    gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t1, 1, e->ha, E);
                qa_ready = 0;
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                float *st = f->s->conv + (size_t)f->s->conv_idx[l] * (c->conv_k - 1) * E;
                lfm_gpu_short_conv(e->gpu, b0, 3 * E, e->ha, E, st, L->conv, f->n, E, c->conv_k);
                if (pr) { lfm_gpu_sync(e->gpu); PT(conv); }
                mm_task t2[] = { { &L->out_proj, b2, E } };
                gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t2, 1, e->ha, E);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                res = b2;
            } else if (c->kind[l] == L_GDN) {
                const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
                const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
                float *dec = b3, *bet = b3 + (size_t)f->n * Hv;
                lfm_gpu_gdn_prep_alpha_beta(e->gpu, e->ha, E, L->ssm_alpha, L->ssm_beta,
                                            L->ssm_dt, L->ssm_a, dec, bet, f->n, E, Hv);
                mm_task t1[] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
                if (qa_ready && gpu_tasks_match_had128(f, t1, 2, qa_sign))
                    lfm_gpu_mm_async(e->gpu, t1, 2, e->qa, E / QK_PTQ1_0, f->n);
                else
                    gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t1, 2, e->ha, E);
                qa_ready = 0;
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                const int gi = f->s->gdn_idx[l];
                float *g_conv = f->s->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
                float *g_st   = f->s->gdn + (size_t)gi * Hv * S * S;
                if (gdn_on_gpu) {
                    lfm_gpu_gdn_conv_silu(e->gpu, b0, CC, g_conv, L->conv_t, f->n, CC, c->conv_k);
                    lfm_gpu_gdn_l2_norm_qk(e->gpu, b0, CC, f->n, Hk, S, c->eps, 1.0f / sqrtf((float)S));
                    lfm_gpu_gdn_recurrence(e->gpu, b0, CC, b0 + Hk * S, CC, b0 + 2 * Hk * S, CC,
                                           dec, bet, g_st, b2, DI, f->n, Hk, Hv, S);
                } else {
                    lfm_gpu_sync(e->gpu);
                    ops_gdn_conv_silu_qk(f, b0, g_conv);
                    ops_gdn_step(f, b0, dec, bet, g_st, b2);
                }
                if (pr) { if (gdn_on_gpu) lfm_gpu_sync(e->gpu); PT(conv); }
                mm_task t2[] = { { &L->out_proj, b0, E } };
                if (gpu_had_q8 && L->out_proj.had_block == 128 && S == 128 && (DI % 128) == 0) {
                    int hb_tmp = 0, nk = 0, rep = 0, hd = 0;
                    const int8_t *out_sign = NULL;
                    task_had_params(f, &L->out_proj, &hb_tmp, &out_sign, &nk, &rep, &hd);
                    lfm_gpu_gdn_norm_gate_had128_q8(e->gpu, b2, DI, b1, DI, L->ssm_norm,
                                                    e->qa, DI / QK_PTQ1_0, out_sign,
                                                    f->n, Hv, nk, rep, c->eps);
                    lfm_gpu_mm_async(e->gpu, t2, 1, e->qa, DI / QK_PTQ1_0, f->n);
                } else {
                    lfm_gpu_gdn_norm_gate(e->gpu, b2, DI, b1, DI, L->ssm_norm, e->ha, DI, NULL, 0, NULL, 0, f->n, Hv, S, c->eps);
                    gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t2, 1, e->ha, DI);
                }
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                res = b0;
            } else {
                const int kv_l = lfm_layer_kv_head(c, l), d_l = lfm_layer_head_dim(c, l);
                const int hd_l = c->n_head * d_l, kvd_l = kv_l * d_l;
                const int q_mult = c->q_gate[l] ? 2 : 1;
                mm_task t1[4];
                int nt1 = 0;
                t1[nt1++] = (mm_task){ &L->q, b0, q_mult * hd_l };
                t1[nt1++] = (mm_task){ &L->k, b1, kvd_l };
                if (L->v.w)    t1[nt1++] = (mm_task){ &L->v, b2, kvd_l };
                if (L->gate.w) t1[nt1++] = (mm_task){ &L->gate, b3, c->n_head };
                if (qa_ready && gpu_tasks_match_had128(f, t1, nt1, qa_sign))
                    lfm_gpu_mm_async(e->gpu, t1, nt1, e->qa, E / QK_PTQ1_0, f->n);
                else
                    gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t1, nt1, e->ha, E);
                qa_ready = 0;
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_attn); }
                int a = f->s->attn_idx[l];
                const float *ifreq = c->window[l] ? e->inv_freq_swa_f32 : e->inv_freq_f32;
                const float *v_in = L->v.w ? b2 : b1;
                float *q_ptr = b0;
                const float *g_in = L->gate.w ? b3 : NULL;
                int ld_gate = c->n_head;
                if (c->q_gate[l]) {
                    lfm_gpu_split_q_gate(e->gpu, b0, 2 * hd_l, b3, hd_l, f->n, c->n_head, d_l);
                    q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
                }
                const int r_dim = c->window[l] ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : d_l)
                                               : (c->rope_dim > 0 ? c->rope_dim : d_l);
                lfm_gpu_attn_qk_prep_rope(e->gpu, q_ptr, hd_l, b1, kvd_l, v_in, kvd_l, L->q_norm, L->k_norm,
                                          ifreq, f->s->kc[a], f->s->vc[a],
                                          f->pos0, c->window[l], f->s->cap_a[a],
                                          f->n, c->n_head, kv_l, d_l, c->eps, c->v_norm, r_dim);
                if (pr) { lfm_gpu_sync(e->gpu); PT(qk_prep); }
                float sc = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)d_l);
                lfm_gpu_attn_flash(e->gpu, q_ptr, hd_l, f->s->kc[a], f->s->vc[a], g_in, ld_gate,
                                   NULL, hd_l, e->ha, f->pos0, c->window[l], f->s->cap_a[a], sc,
                                   f->n, c->n_head, kv_l, d_l);
                if (pr) { lfm_gpu_sync(e->gpu); if (c->window[l]) PT(attn_swa); else PT(attn_glob); }
                mm_task t2[] = { { &L->o, b0, E } };
                gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t2, 1, e->ha, hd_l);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_attn); }
                res = b0;
            }
            const float *post_op_w = L->ffn_norm ? L->post_attn_norm : NULL;
            const float *ffn_in_w  = L->ffn_norm ? L->ffn_norm : L->post_attn_norm;
            const int ffn_fused_ptq = gpu_had_q8 &&
                                      L->ffn_gate.type == GT_PTQ1_0 && L->ffn_up.type == GT_PTQ1_0 &&
                                      L->ffn_down.type == GT_PTQ1_0 &&
                                      L->ffn_gate.had_block == 128 && L->ffn_up.had_block == 128 &&
                                      L->ffn_down.had_block == 128 &&
                                      L->ffn_gate.had_sign == L->ffn_up.had_sign &&
                                      (E % 128) == 0 && (FF % 128) == 0;
            if (ffn_fused_ptq) {
                lfm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(e->gpu, e->x, E, res, E, post_op_w, ffn_in_w,
                                                              NULL, E, e->qa, E / QK_PTQ1_0, L->ffn_gate.had_sign,
                                                              f->n, E, c->eps, 1.0f);
            } else {
                lfm_gpu_fused_add_rmsnorm_f16(e->gpu, e->x, E, res, E, post_op_w, ffn_in_w, e->ha, E, f->n, E, c->eps);
            }
            if (pr) { lfm_gpu_sync(e->gpu); PT(postnorm); }

            mm_task t4[] = { { &L->ffn_down, b2, E } };
            if (gpu_sys_f16) {
                lfm_gpu_gemm_gate_up_act_f16_async(e->gpu, e->ha, E, L->ffn_gate.fp16_b, L->ffn_up.fp16_b,
                                                   e->hb, FF, f->n, E, FF, c->ffn_act);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }
                gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t4, 1, e->hb, FF);
            } else if (L->ffn_gate.type == GT_Q4_0 && L->ffn_up.type == GT_Q4_0 &&
                       !L->ffn_gate.had_block && !L->ffn_up.had_block) {
                lfm_gpu_mm_q4_f16_gate_up_act_async(e->gpu, &L->ffn_gate, &L->ffn_up,
                                                    e->ha, E, e->hb, FF, f->n, c->ffn_act);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }
                gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t4, 1, e->hb, FF);
            } else if (ffn_fused_ptq) {
                lfm_gpu_mm_ptq1_0_q8_gate_up_silu_had128_async(e->gpu, &L->ffn_gate, &L->ffn_up,
                                                               e->qa, E / QK_PTQ1_0,
                                                               (block_q8 *)e->hb, FF / QK_PTQ1_0,
                                                               L->ffn_down.had_sign, f->n, c->ffn_act);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }
                lfm_gpu_mm_async(e->gpu, t4, 1, (const block_q8 *)e->hb, FF / QK_PTQ1_0, f->n);
            } else {
                mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
                gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t3, 2, e->ha, E);
                lfm_gpu_act_mul_f16(e->gpu, b0, FF, b1, FF, e->hb, FF, f->n, FF, c->ffn_act);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }
                gpu_mm_had_f16(f, gpu_sys_f16, gpu_had_q8, t4, 1, e->hb, FF);
            }
            if (pr) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }

            const float *next_w = l + 1 < c->n_layer ? f->m->layer[l + 1].attn_norm : f->m->out_norm;
            const float out_scale = L->out_scale ? *L->out_scale : 1.0f;
            qa_ready = 0;
            qa_sign = NULL;
            if (gpu_had_q8 && l + 1 < c->n_layer && (E % 128) == 0) {
                const lfm_layer *L1 = &f->m->layer[l + 1];
                const qmat *m1 = (c->kind[l + 1] == L_ATTN) ? &L1->q : &L1->in_proj;
                if (m1->had_block == 128) {
                    void *ha_next = (c->kind[l + 1] == L_GDN) ? e->ha : NULL;
                    if (lfm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(e->gpu, e->x, E, b2, E,
                                                                      L->post_ffn_norm, next_w, ha_next, E,
                                                                      e->qa, E / QK_PTQ1_0, m1->had_sign,
                                                                      f->n, E, c->eps, out_scale) == 0) {
                        qa_ready = 1;
                        qa_sign = m1->had_sign;
                    }
                }
            }
            if (!qa_ready) {
                lfm_gpu_fused_add_rmsnorm_scale_f16(e->gpu, e->x, E, b2, E, L->post_ffn_norm, next_w, e->ha, E, f->n, E, c->eps, out_scale);
            }
            if (pr) { lfm_gpu_sync(e->gpu); PT(postnorm); }
            if (gpu_layer_events) lfm_gpu_signal_layer(e->gpu, l);
        }
        if (gpu_layer_events && f->s && f->s->layer_cb) {
            if (lfm_gpu_sync_cb(e->gpu, f->s->layer_cb, f->s->layer_cb_user, f->s->abort_flag) != 0)
                return -3;
        } else {
            lfm_gpu_sync(e->gpu);
        }
        PT(mm_ffn);
        if (f->s && f->s->abort_flag &&
            (*f->s->abort_flag >= 2 || (f->n > 1 && !f->conv_snaps && *f->s->abort_flag))) return -3;
        if (logits) { ops_head(f, logits); PT(head); }
        if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) return -3;
        return 0;
    }
    int norm_q_ready = 0;
    for (int l = 0; l < c->n_layer; l++) {
        if (f->s && f->s->abort_flag &&
            (*f->s->abort_flag >= 2 || (f->n > 1 && !f->conv_snaps && *f->s->abort_flag))) {
            if (gpu_pipe) lfm_gpu_sync(e->gpu);
            return -3;
        }
        const lfm_layer *L = &f->m->layer[l];
        f->L = L; f->layer = l;
        const int trace_on = (f->s && f->s->trace_cb && f->s->trace_pos >= f->pos0 && f->s->trace_pos < f->pos0 + f->n);
        const int tt = trace_on ? (f->s->trace_pos - f->pos0) : 0;
        const float *post_op_w = L->ffn_norm ? L->post_attn_norm : NULL;
        const float *ffn_in_w  = L->ffn_norm ? L->ffn_norm : L->post_attn_norm;
        int ffn_nq_done = 0;
        if (!norm_q_ready) { ops_norm_quant(f, e->x, E, L->attn_norm); PT(norm_q); }
        norm_q_ready = 0;
        if (trace_on) trace_emit_q8(f, gpu_pipe, l, "norm_q8", e->qa + (size_t)tt * f->qstride, E);
        if (c->kind[l] == L_CONV) {
            mm_task t1[] = { { &L->in_proj, b0, 3 * E } };
            ops_mm(f, t1, 1); PT(mm_conv);
            if (gpu_pipe && !f->conv_snaps &&
                lfm_gpu_short_conv_f32(e->gpu, b0, 3 * E, b1, E,
                                       f->s->conv + (size_t)f->s->conv_idx[l] * (c->conv_k - 1) * E,
                                       L->conv, f->n, E, c->conv_k) == 0) {
                PT(conv);
            } else {
                if (gpu_pipe) lfm_gpu_sync(e->gpu);
                ops_conv(f, b0, b1); PT(conv);
            }
            ops_quant(f, b1, E, E); PT(norm_q);
            mm_task t2[] = { { &L->out_proj, b2, E } };
            ops_mm(f, t2, 1); PT(mm_conv);
            if (gpu_pipe && !has_trace && (E % QK) == 0 &&
                lfm_gpu_fused_add_rmsnorm_q8(e->gpu, e->x, E, b2, E, post_op_w, ffn_in_w,
                                             e->qa, E / QK, f->n, E, c->eps, 1.0f) == 0) {
                f->qstride = E / QK;
                ffn_nq_done = 1;
            } else {
                ops_postnorm_res(f, b2, E, post_op_w);
            }
            PT(postnorm);
        } else if (c->kind[l] == L_GDN) {
            const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
            const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
            mm_task t1[] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
            ops_mm(f, t1, 2);
            if (pr && gpu_pipe) lfm_gpu_sync(e->gpu);
            PT(mm_conv);
            float *dec = b3, *bet = b3 + (size_t)f->n * Hv;
            const int gi = f->s->gdn_idx[l];
            float *g_conv = f->s->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
            float *g_st   = f->s->gdn + (size_t)gi * Hv * S * S;
            const char *gdn_gpu_env = getenv("LFMX_GDN_GPU");
            if (gpu_pipe && !f->conv_snaps && (!gdn_gpu_env || *gdn_gpu_env != '0') &&
                lfm_gpu_gdn_prep_alpha_beta_q8(e->gpu, e->qa, f->qstride, L->ssm_alpha, L->ssm_beta,
                                               L->ssm_dt, L->ssm_a, dec, bet, f->n, E, Hv) == 0) {
                lfm_gpu_gdn_conv_silu(e->gpu, b0, CC, g_conv, L->conv_t, f->n, CC, c->conv_k);
                lfm_gpu_gdn_l2_norm_qk(e->gpu, b0, CC, f->n, Hk, S, c->eps, 1.0f / sqrtf((float)S));
                if (trace_on) trace_emit_f32(f, 1, l, "gdn_qk_v", b0 + (size_t)tt * CC, CC);
                lfm_gpu_gdn_recurrence(e->gpu, b0, CC, b0 + Hk * S, CC, b0 + 2 * Hk * S, CC,
                                       dec, bet, g_st, b2, DI, f->n, Hk, Hv, S);
                if (trace_on) trace_emit_f32(f, 1, l, "gdn_out", b2 + (size_t)tt * DI, DI);
                lfm_gpu_gdn_norm_gate(e->gpu, b2, DI, b1, DI, L->ssm_norm, NULL, 0, NULL, 0,
                                      e->qa, DI / QK, f->n, Hv, S, c->eps);
                f->qstride = DI / QK;
                if (pr) lfm_gpu_sync(e->gpu);
                PT(conv);
            } else {
                if (gpu_pipe) lfm_gpu_sync(e->gpu);
                /* Bonsai CPU norm writes fa; ops_mm rotates a separate scratch copy. */
                if (fw_had_block(f) && !gpu_pipe)
                    ops_gdn_prep_from_norm(f, e->fa, e->maxk, dec, bet);
                else
                    ops_gdn_prep_alpha_beta(f, dec, bet);
                ops_gdn_conv_silu_qk(f, b0, g_conv);
                if (trace_on) trace_emit_f32(f, 0, l, "gdn_qk_v", b0 + (size_t)tt * CC, CC);
                ops_gdn_step(f, b0, dec, bet, g_st, b2); PT(conv);
                if (trace_on) trace_emit_f32(f, 0, l, "gdn_out", b2 + (size_t)tt * DI, DI);
                ops_gdn_norm_gate(f, b2, b1, b0);
                ops_quant(f, b0, DI, DI);
                if (pr && gpu_pipe) lfm_gpu_sync(e->gpu);
                PT(norm_q);
            }
            if (trace_on) trace_emit_q8(f, gpu_pipe, l, "gdn_q8", e->qa + (size_t)tt * f->qstride, DI);
            mm_task t2[] = { { &L->out_proj, b2, E } };
            ops_mm(f, t2, 1);
            if (pr && gpu_pipe) lfm_gpu_sync(e->gpu);
            PT(mm_conv);
            if (trace_on) trace_emit_f32(f, gpu_pipe, l, "gdn_o", b2 + (size_t)tt * E, E);
            if (gpu_pipe && !has_trace && (E % QK) == 0 &&
                lfm_gpu_fused_add_rmsnorm_q8(e->gpu, e->x, E, b2, E, post_op_w, ffn_in_w,
                                             e->qa, E / QK, f->n, E, c->eps, 1.0f) == 0) {
                f->qstride = E / QK;
                ffn_nq_done = 1;
            } else {
                ops_postnorm_res(f, b2, E, post_op_w);
            }
            if (pr && gpu_pipe) lfm_gpu_sync(e->gpu);
            PT(postnorm);
            if (trace_on) trace_emit_f32(f, gpu_pipe, l, "post_attn", e->x + (size_t)tt * E, E);
        } else {
            const int kv_l = lfm_layer_kv_head(c, l), d_l = lfm_layer_head_dim(c, l);
            const int hd_l = c->n_head * d_l, kvd_l = kv_l * d_l;
            const int q_mult = c->q_gate[l] ? 2 : 1;
            mm_task t1[4];
            int nt1 = 0;
            t1[nt1++] = (mm_task){ &L->q, b0, q_mult * hd_l };
            t1[nt1++] = (mm_task){ &L->k, b1, kvd_l };
            if (L->v.w)    t1[nt1++] = (mm_task){ &L->v, b2, kvd_l };
            if (L->gate.w) t1[nt1++] = (mm_task){ &L->gate, b3, c->n_head };
            ops_mm(f, t1, nt1);
            const float *v_in = L->v.w ? b2 : b1;
            float *q_ptr = b0;
            const float *g_in = L->gate.w ? b3 : NULL;
            int ld_gate = c->n_head;
            int a = f->s->attn_idx[l];
            if (gpu_pipe) {
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_attn); }
                if (c->q_gate[l]) {
                    lfm_gpu_split_q_gate(e->gpu, b0, 2 * hd_l, b3, hd_l, f->n, c->n_head, d_l);
                    q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
                }
                if (trace_on) {
                    trace_emit_f32(f, 1, l, "attn_q_pre", q_ptr + (size_t)tt * hd_l, hd_l);
                    trace_emit_f32(f, 0, l, "attn_k_pre", b1 + (size_t)tt * kvd_l, kvd_l);
                }
                const float *ifreq = c->window[l] ? e->inv_freq_swa_f32 : e->inv_freq_f32;
                const int r_dim = c->window[l] ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : d_l)
                                               : (c->rope_dim > 0 ? c->rope_dim : d_l);
                lfm_gpu_attn_qk_prep_rope(e->gpu, q_ptr, hd_l, b1, kvd_l, v_in, kvd_l, L->q_norm, L->k_norm,
                                          ifreq, f->s->kc[a], f->s->vc[a],
                                          f->pos0, c->window[l], f->s->cap_a[a],
                                          f->n, c->n_head, kv_l, d_l, c->eps, c->v_norm, r_dim);
                if (pr) lfm_gpu_sync(e->gpu);
                PT(qk_prep);
                if (trace_on) {
                    int slot = c->window[l] > 0 ? (f->s->trace_pos % f->s->cap_a[a]) : f->s->trace_pos;
                    trace_emit_f32(f, 1, l, "attn_q_prep", q_ptr + (size_t)tt * hd_l, hd_l);
                    trace_emit_kv(f, 0, l, "attn_k_cache", f->s->kc[a], slot, kvd_l);
                    trace_emit_kv(f, 0, l, "attn_v_cache", f->s->vc[a], slot, kvd_l);
                }
                float sc = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)d_l);
                f->qstride = hd_l / QK;
                lfm_gpu_attn_flash_q8(e->gpu, q_ptr, hd_l, f->s->kc[a], f->s->vc[a], g_in, ld_gate,
                                      b2, hd_l, NULL, e->qa, f->qstride,
                                      f->pos0, c->window[l], f->s->cap_a[a], sc,
                                      f->n, c->n_head, kv_l, d_l);
                if (pr) lfm_gpu_sync(e->gpu);
                if (c->window[l]) PT(attn_swa); else PT(attn_glob);
            } else {
                if (c->q_gate[l]) {
                    ops_split_q_gate(f, b0, b3, hd_l);
                    q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
                }
                PT(mm_attn);
                if (trace_on) {
                    trace_emit_f32(f, 0, l, "attn_q_pre", q_ptr + (size_t)tt * hd_l, hd_l);
                    trace_emit_f32(f, 0, l, "attn_k_pre", b1 + (size_t)tt * kvd_l, kvd_l);
                }
                ops_qk_prep(f, q_ptr, b1, v_in); PT(qk_prep);
                if (trace_on) {
                    int slot = c->window[l] > 0 ? (f->s->trace_pos % f->s->cap_a[a]) : f->s->trace_pos;
                    trace_emit_f32(f, 0, l, "attn_q_prep", q_ptr + (size_t)tt * hd_l, hd_l);
                    trace_emit_kv(f, 0, l, "attn_k_cache", f->s->kc[a], slot, kvd_l);
                    trace_emit_kv(f, 0, l, "attn_v_cache", f->s->vc[a], slot, kvd_l);
                }
                ops_attention_ex(f, q_ptr, g_in, ld_gate, b2);
                if (c->window[l]) PT(attn_swa); else PT(attn_glob);
                ops_quant(f, b2, hd_l, hd_l);
            }
            if (trace_on) trace_emit_q8(f, gpu_pipe, l, "attn_out_q8", e->qa + (size_t)tt * f->qstride, hd_l);
            if (pr && gpu_pipe) lfm_gpu_sync(e->gpu);
            PT(norm_q);
            mm_task t2[] = { { &L->o, b0, E } };
            ops_mm(f, t2, 1);
            if (pr && gpu_pipe) lfm_gpu_sync(e->gpu);
            PT(mm_attn);
            if (trace_on) trace_emit_f32(f, gpu_pipe, l, "attn_o", b0 + (size_t)tt * E, E);
            if (gpu_pipe && !has_trace && (E % QK) == 0 &&
                lfm_gpu_fused_add_rmsnorm_q8(e->gpu, e->x, E, b0, E, post_op_w, ffn_in_w,
                                             e->qa, E / QK, f->n, E, c->eps, 1.0f) == 0) {
                f->qstride = E / QK;
                ffn_nq_done = 1;
            } else {
                ops_postnorm_res(f, b0, E, post_op_w);
            }
            if (pr && gpu_pipe) lfm_gpu_sync(e->gpu);
            PT(postnorm);
            if (trace_on) trace_emit_f32(f, gpu_pipe, l, "post_attn", e->x + (size_t)tt * E, E);
        }
        if (!ffn_nq_done) { ops_norm_quant(f, e->x, E, ffn_in_w); PT(norm_q); }
        mm_task t4[] = { { &L->ffn_down, b2, E } };
        if (gpu_pipe && L->ffn_gate.type == GT_Q4_0 && L->ffn_up.type == GT_Q4_0 &&
            lfm_gpu_gemm_q4_gate_up_act_async(e->gpu, L->ffn_gate.qs, L->ffn_gate.d,
                                              L->ffn_up.qs, L->ffn_up.d,
                                              e->qa, f->qstride, (block_q8 *)b0, FF / QK,
                                              f->n, E, FF, c->ffn_act) == 0) {
            PT(mm_ffn);
            if (lfm_gpu_mm_async(e->gpu, t4, 1, (const block_q8 *)b0, FF / QK, f->n) != 0) {
                lfm_gpu_sync(e->gpu);
                block_q8 *saved_qa = e->qa;
                e->qa = (block_q8 *)b0;
                f->qstride = FF / QK;
                ops_mm(f, t4, 1);
                e->qa = saved_qa;
            }
            PT(mm_ffn);
        } else {
            if (!gpu_pipe && !trace_on && f->n == 1 && e->mtp_fused_ffn &&
                ops_ffn_gate_up_quant(f, &L->ffn_gate, &L->ffn_up, c->ffn_act, (block_q8 *)b0) == 0) {
                PT(mm_ffn);
                block_q8 *saved_qa = e->qa;
                int saved_qs = f->qstride;
                e->qa = (block_q8 *)b0;
                f->qstride = FF / QK;
                ops_mm(f, t4, 1); PT(mm_ffn);
                e->qa = saved_qa;
                f->qstride = saved_qs;
            } else {
                mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
                ops_mm(f, t3, 2); PT(mm_ffn);
                ops_act_mul_quant(f, b0, b1, FF, c->ffn_act); PT(silu_q);
                ops_mm(f, t4, 1); PT(mm_ffn);
            }
        }
        const float out_scale = L->out_scale ? *L->out_scale : 1.0f;
        if (gpu_pipe && !has_trace && (E % QK) == 0 && l + 1 < c->n_layer &&
            lfm_gpu_fused_add_rmsnorm_q8(e->gpu, e->x, E, b2, E, L->post_ffn_norm,
                                         f->m->layer[l + 1].attn_norm, e->qa, E / QK,
                                         f->n, E, c->eps, out_scale) == 0) {
            f->qstride = E / QK;
            norm_q_ready = 1;
            PT(postnorm);
        } else {
            ops_postnorm_res_scale(f, b2, E, L->post_ffn_norm, out_scale); PT(postnorm);
        }
        if (trace_on) {
            trace_emit_f32(f, gpu_pipe, l, "ffn_down", b2 + (size_t)tt * E, E);
            trace_emit_f32(f, gpu_pipe, l, "post_ffn", e->x + (size_t)tt * E, E);
        }
        if (gpu_layer_events) {
            lfm_gpu_signal_layer(e->gpu, l);
        } else if (!gpu_pipe && f->n > 1 && !f->conv_snaps && f->s && f->s->layer_cb) {
            f->s->layer_cb(f->s->layer_cb_user, l + 1, c->n_layer);
        }
    }
    /* A speculative GPU head can follow the trunk without a host barrier.
     * ops_head synchronizes before CPU fallback and before returning logits. */
    if (gpu_pipe && (!e->gpu_head || !logits || !f->all_logits || (gpu_layer_events && f->s && f->s->layer_cb))) {
        if (gpu_layer_events && f->s && f->s->layer_cb) {
            if (lfm_gpu_sync_cb(e->gpu, f->s->layer_cb, f->s->layer_cb_user, f->s->abort_flag) != 0)
                return -3;
        } else {
            lfm_gpu_sync(e->gpu);
        }
        PT(mm_ffn);
    }
    if (f->s && f->s->abort_flag &&
        (*f->s->abort_flag >= 2 || (f->n > 1 && !f->conv_snaps && *f->s->abort_flag))) {
        if (gpu_pipe) lfm_gpu_sync(e->gpu);
        return -3;
    }
    if (logits) { ops_head(f, logits); PT(head); }
    if (f->s && f->s->abort_flag && *f->s->abort_flag >= 2) return -3;
#undef PT
    return 0;
}


static int mtp_ensure_h_buf(lfm_session *s, int need);
static int mtp_run_nextn(lfm_session *s, const int32_t *tok, const float *h_prev, int n,
                         int pos0, float *logits, float *h_next_out);

static void gdn_verify_commit(lfm_session *s) {
    if (!s || !s->gdn_verify_pending) return;
    lfm_engine *e = s->e;
    double commit_start = e && e->prof_on ? prof_now() : 0;
    if (e && e->gdn_verify && e->gdn_verify_owner == s) {
        float *tmp = s->gdn; s->gdn = e->gdn_verify; e->gdn_verify = tmp;
        int tg = s->gdn_is_gpu; s->gdn_is_gpu = e->gdn_verify_is_gpu; e->gdn_verify_is_gpu = tg;
        e->gdn_verify_owner = NULL;
    }
    s->gdn_verify_pending = 0;
    if (e && e->prof_on) e->mtp_prof.commit += prof_now() - commit_start;
}

static int gdn_verify_ensure(lfm_session *s, int n) {
    if (!s || s->n_gdn <= 0) return 0;
    lfm_engine *e = s->e;
    if (e->gdn_verify_owner && e->gdn_verify_owner != s && e->gdn_verify_owner->gdn_verify_pending)
        gdn_verify_commit(e->gdn_verify_owner);
    const size_t gm = gdn_mat_bytes(s);
    if (gm > e->gdn_verify_bytes) {
        int is_gpu = 0;
        float *nb = lfm_gpu_alloc_host(gm, 4096, &is_gpu);
        if (!nb) return -1;
        lfm_gpu_free_host(e->gdn_verify, e->gdn_verify_is_gpu);
        e->gdn_verify = nb;
        e->gdn_verify_is_gpu = is_gpu;
        e->gdn_verify_bytes = gm;
    }
    if (n > e->gdn_log_cap) {
        const lfm_config *c = &e->m->cfg;
        int ncap = n < 16 ? 16 : n;
        size_t per_tok = (size_t)c->ssm_conv_channels + 2 * (size_t)c->ssm_dt_rank;
        float *nl = realloc(e->gdn_log, (size_t)s->n_gdn * (size_t)ncap * per_tok * sizeof(float));
        if (!nl) return -1;
        e->gdn_log = nl;
        e->gdn_log_cap = ncap;
    }
    return 0;
}


static int mtp_ensure_pend_buf(lfm_session *s, int need) {
    if (need <= s->mtp_pend_cap) return 0;
    int ncap = need < 16 ? 16 : need;
    const int H = mtp_h_dim(s->e->m);
    int32_t *nt = realloc(s->mtp_pend_toks, (size_t)ncap * sizeof(int32_t));
    if (!nt) return -1;
    s->mtp_pend_toks = nt;
    float *nh = realloc(s->mtp_pend_h, (size_t)ncap * (size_t)H * sizeof(float));
    if (!nh) return -1;
    s->mtp_pend_h = nh;
    s->mtp_pend_cap = ncap;
    return 0;
}


static void mtp_flush_pending(lfm_session *s) {
    if (!s || s->mtp_pend_n <= 0) return;
    if (s->mtp_on && s->e && mtp_is_nextn(s->e->m)) {
        mtp_run_nextn(s, s->mtp_pend_toks, s->mtp_pend_h, s->mtp_pend_n, s->mtp_pos, NULL, NULL);
        s->mtp_pos += s->mtp_pend_n;
    }
    s->mtp_pend_n = 0;
}

static int lfm_forward_impl(lfm_session *s, const int32_t *tokens, int n, float *logits) {
    lfm_engine *e = s->e; const lfm_model *m = e->m; const lfm_config *c = &m->cfg;
    if (n < 1 || !tokens) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return -1;
    if (n > s->ctx - s->pos) return -2;
    gdn_verify_commit(s);
    if (s->mtp_pend_n > 0) mtp_flush_pending(s);
    engine_ensure_batch(e, n);
    if (session_reserve(s, s->pos + n)) return -2;
    if (s->mtp_on && mtp_is_nextn(m) && mtp_ensure_h_buf(s, e->B + 2)) return -2;
    if (s->dspark && lfm_dspark_ensure_tap(s->dspark, e->B)) return -2;
    for (int off = 0; off < n; off += e->B) {
        if (s->abort_flag && *s->abort_flag) return -3;
        int cn = n - off < e->B ? n - off : e->B;
        fw_t f = { 0 };
        f.e = e; f.s = s; f.m = m; f.c = c; f.n = cn; f.pos0 = s->pos;
        if (s->dspark) {
            f.dspark_tap = s->dspark->tap_buf;
            f.dspark_target_layers = s->dspark->dm->target_layers;
            f.dspark_n_taps = s->dspark->dm->n_target_layers;
        }
        if (s->mtp_on && m->mtp.kind == LFM_MTP_QWEN4EXP_NEXTN) {
            f.mtp_h_out = s->mtp_h_buf + (size_t)mtp_h_dim(m);
        }
        if (run_chunk(&f, tokens + off, NULL, (off + cn == n) ? logits : NULL) != 0) return -3;
        if (s->dspark) {
            lfm_dspark_ingest_hidden(s, s->dspark->tap_buf, cn, s->pos);
        }
        if (s->mtp_on) {
            const int E = c->n_embd;
            if (m->mtp.kind == LFM_MTP_GEMMA4_AST) {
                if (off + cn == n) {
                    if (logits != NULL && !e->fp16)
                        memcpy(s->mtp_pending_h, e->hlast, sizeof(float) * (size_t)E);
                    else
                        ops_rmsnorm(e->x + (size_t)(cn - 1) * E, m->out_norm, s->mtp_pending_h, E, c->eps);
                    s->mtp_has_pending = 1;
                }
            } else if (mtp_is_nextn(m)) {
                const int H = mtp_h_dim(m);
                if (m->mtp.kind == LFM_MTP_QWEN35_NEXTN) {
                    for (int t = 0; t < cn; t++)
                        ops_rmsnorm(e->x + (size_t)t * E, m->out_norm, s->mtp_h_buf + (size_t)(t + 1) * H, E, c->eps);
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
                        mtp_run_nextn(s, tokens + off + skip0, s->mtp_h_buf + (size_t)skip0 * H,
                                      cn - skip0, s->mtp_pos, NULL, NULL);
                        s->mtp_pos += (cn - skip0);
                    }
                } else if (cn > 1) {
                    mtp_run_nextn(s, tokens + off + 1, s->mtp_h_buf + H, cn - 1, s->mtp_pos, NULL, NULL);
                    s->mtp_pos += (cn - 1);
                }
                memcpy(s->mtp_pending_h, s->mtp_h_buf + (size_t)cn * H, sizeof(float) * (size_t)H);
                s->mtp_has_pending = 1;
                s->mtp_draft0_tok = -1;
                s->mtp_draft0_pos = -1;
            }
        }
        for (int i = 0; i < cn; i++)
            s->ph[s->pos + i + 1] = (s->ph[s->pos + i] ^ (uint64_t)(tokens[off + i] + 1)) * FNV_PRIME;
        s->pos += cn;
    }
    return 0;
}


int lfm_forward(lfm_session *s, const int32_t *tokens, int n, float *logits) {
    lfm_engine *e = s ? s->e : NULL;
    double start = e && e->prof_on ? prof_now() : 0;
    if (e) pool_enter(e->pool);
    int rc = lfm_forward_impl(s, tokens, n, logits);
    if (e) pool_leave(e->pool);
    if (e && e->prof_on) e->mtp_prof.forward_wall += prof_now() - start;
    return rc;
}

int lfm_forward_qwen_image(lfm_session *s, const float *embd, int width, int height) {
    if (!s || !embd || s->image_width || width <= 0 || height <= 0 ||
        width > (s->ctx - s->pos) / height)
        return -1;
    const lfm_config *c = &s->e->m->cfg;
    const int32_t *sections = c->mrope_sections;
    if (c->arch != ARCH_QWEN35 || c->rope_dim <= 0 || sections[0] <= 0 ||
        sections[1] <= 0 || sections[2] <= 0 || sections[3] != 0 ||
        (int64_t)sections[0] + sections[1] + sections[2] != c->rope_dim / 2)
        return -1;
    s->image_start = s->pos;
    s->image_width = width;
    s->image_height = height;
    int rc = lfm_forward_embd(s, embd, width * height, NULL);
    if (rc && s->pos == s->image_start)
        s->image_width = s->image_height = 0;
    return rc;
}

int lfm_forward_embd(lfm_session *s, const float *embd, int n, float *logits) {
    if (!s || !embd || n < 1) return -1;
    lfm_engine *e = s->e; const lfm_model *m = e->m; const lfm_config *c = &m->cfg;
    if (n > s->ctx - s->pos) return -2;
    engine_ensure_batch(e, n);
    if (session_reserve(s, s->pos + n)) return -2;
    const int E = c->n_embd;
    pool_enter(e->pool);
    int rc = 0;
    for (int off = 0; off < n; off += e->B) {
        if (s->abort_flag && *s->abort_flag) { rc = -3; break; }
        int cn = n - off < e->B ? n - off : e->B;
        fw_t f = { 0 };
        f.e = e; f.s = s; f.m = m; f.c = c; f.n = cn; f.pos0 = s->pos;
        if (run_chunk(&f, NULL, embd + (size_t)off * E, (off + cn == n) ? logits : NULL) != 0) { rc = -3; break; }
        for (int i = 0; i < cn; i++) {
            const uint32_t *bits = (const uint32_t *)(embd + (size_t)(off + i) * E);
            uint64_t h = s->ph[s->pos + i];
            for (int k = 0; k < E; k += 8) h = (h ^ (uint64_t)bits[k]) * FNV_PRIME;
            s->ph[s->pos + i + 1] = h;
        }
        s->pos += cn;
    }
    pool_leave(e->pool);
    return rc;
}


static int lfm_forward_spec_impl(lfm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps) {
    lfm_engine *e = s->e; const lfm_model *m = e->m; const lfm_config *c = &m->cfg;
    if (n < 1 || !tokens) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return -1;
    if (n > s->ctx - s->pos) return -2;
    gdn_verify_commit(s);
    if (s->mtp_pend_n > 0) mtp_flush_pending(s);
    engine_ensure_batch(e, n);
    if (session_reserve(s, s->pos + n)) return -2;
    if (s->mtp_on && mtp_ensure_h_buf(s, n)) return -2;
    if (s->dspark && lfm_dspark_ensure_tap(s->dspark, n)) return -2;
    const int cov_gdn = (conv_snaps != NULL && s->n_gdn > 0);
    if (cov_gdn && gdn_verify_ensure(s, n) != 0) return -2;
    const int pos_before = s->pos;
    double mtp_t = e->prof_on && s->mtp_on ? prof_now() : 0;
    double mtp_head = e->prof_on && s->mtp_on ? e->prof[0].head + e->prof[1].head : 0;
    s->mtp_h_n = 0;
    s->dspark_tap_pos0 = pos_before;
    s->dspark_tap_n = s->dspark ? n : 0;
    const size_t snap_bytes = lfm_session_conv_bytes(s);
    const size_t conv_floats = snap_bytes / sizeof(float);
    for (int off = 0; off < n; off += e->B) {
        if (s->abort_flag && *s->abort_flag) return -3;
        int cn = n - off < e->B ? n - off : e->B;
        fw_t f = { 0 };
        f.e = e; f.s = s; f.m = m; f.c = c; f.n = cn; f.pos0 = s->pos;
        f.all_logits = (logits != NULL);
        f.conv_snaps = conv_snaps ? conv_snaps + (size_t)off * conv_floats : NULL;
        f.conv_bytes = snap_bytes;
        if (s->dspark) {
            const int n_taps = s->dspark->dm->n_target_layers;
            f.dspark_tap = s->dspark->tap_buf + (size_t)off * n_taps * c->n_embd;
            f.dspark_target_layers = s->dspark->dm->target_layers;
            f.dspark_n_taps = n_taps;
        }
        if (cov_gdn) {
            f.gdn_in_state = (off == 0) ? s->gdn : e->gdn_verify;
            f.gdn_verify = e->gdn_verify;
            f.gdn_log = e->gdn_log;
            f.gdn_log_t0 = off;
            f.gdn_log_cap = e->gdn_log_cap;
        }
        if (s->mtp_on && m->mtp.kind == LFM_MTP_QWEN4EXP_NEXTN) {
            f.mtp_h_out = s->mtp_h_buf + (size_t)s->mtp_h_n * mtp_h_dim(m);
        }
        if (run_chunk(&f, tokens + off, NULL, logits ? logits + (size_t)off * c->n_vocab : NULL) != 0) return -3;
        if (s->mtp_on) {
            const int E = c->n_embd;
            if (m->mtp.kind == LFM_MTP_QWEN4EXP_NEXTN) {
                /* f.mtp_h_out already captured res_hc into s->mtp_h_buf */
            } else if (logits != NULL) {
                memcpy(s->mtp_h_buf + (size_t)s->mtp_h_n * E, e->hlast, sizeof(float) * (size_t)cn * E);
            } else {
                for (int t = 0; t < cn; t++)
                    ops_rmsnorm(e->x + (size_t)t * E, m->out_norm, s->mtp_h_buf + (size_t)(s->mtp_h_n + t) * E, E, c->eps);
            }
            s->mtp_h_n += cn;
        }
        for (int i = 0; i < cn; i++)
            s->ph[s->pos + i + 1] = (s->ph[s->pos + i] ^ (uint64_t)(tokens[off + i] + 1)) * FNV_PRIME;
        s->pos += cn;
    }
    if (cov_gdn) {
        s->gdn_verify_pending = 1;
        s->gdn_verify_pos0 = pos_before;
        s->gdn_verify_n = n;
        e->gdn_verify_owner = s;
    }
    if (e->prof_on && (s->mtp_on || s->dspark)) {
        e->mtp_prof.verify += prof_now() - mtp_t;
        e->mtp_prof.verify_head += e->prof[0].head + e->prof[1].head - mtp_head;
        if (n <= 16) e->mtp_prof.verify_batch[n]++;
    }
    return 0;
}


int lfm_forward_spec(lfm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps) {
    lfm_engine *e = s ? s->e : NULL;
    double start = e && e->prof_on ? prof_now() : 0;
    if (e) pool_enter(e->pool);
    int rc = lfm_forward_spec_impl(s, tokens, n, logits, conv_snaps);
    if (e) pool_leave(e->pool);
    if (e && e->prof_on) e->mtp_prof.verify_wall += prof_now() - start;
    return rc;
}

static void lfm_session_rollback_impl(lfm_session *s, int target_pos, const float *saved_conv) {
    if (!s || target_pos < 0 || target_pos > s->pos) return;
    if (saved_conv) {
        const size_t cb = conv_state_bytes(s), gc = gdn_conv_bytes(s), pc = ple_conv_bytes(s);
        const char *src = (const char *)saved_conv;
        if (cb > 0 && s->conv)     { memcpy(s->conv, src, cb); src += cb; }
        if (gc > 0 && s->gdn_conv) { memcpy(s->gdn_conv, src, gc); src += gc; }
        if (pc > 0 && s->ple_conv) { memcpy(s->ple_conv, src, pc); }
    }
    if (s->gdn_verify_pending) {
        int keep = target_pos - s->gdn_verify_pos0;
        if (keep >= s->gdn_verify_n) {
            gdn_verify_commit(s);
        } else if (keep > 0 && s->e && s->e->gdn_log) {
            lfm_engine *e = s->e;
            const lfm_model *m = e->m;
            const lfm_config *c = &m->cfg;
            const int C = c->ssm_conv_channels, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
            const int cap = e->gdn_log_cap;
            const size_t layer_stride = (size_t)cap * (size_t)(C + 2 * Hv);
            engine_ensure_batch(e, keep);
            fw_t rf = { 0 };
            rf.e = e; rf.s = s; rf.m = m; rf.c = c; rf.n = keep;
            double replay_start = e->prof_on ? prof_now() : 0;
            for (int l = 0; l < c->n_layer; l++) {
                if (c->kind[l] != L_GDN) continue;
                rf.layer = l; rf.L = &m->layer[l];
                const int gi = s->gdn_idx[l];
                const float *base = e->gdn_log + (size_t)gi * layer_stride;
                const float *lq = base;
                const float *ld = base + (size_t)cap * C;
                const float *lb = base + (size_t)cap * (C + Hv);
                float *g_st = s->gdn + (size_t)gi * Hv * S * S;
                ops_gdn_step(&rf, lq, ld, lb, g_st, e->b[2]);
            }
            if (e->prof_on) { e->mtp_prof.replay += prof_now() - replay_start; e->mtp_prof.replay_calls++; e->mtp_prof.replay_tokens += keep; }
            s->gdn_verify_pending = 0;
            if (e->gdn_verify_owner == s) e->gdn_verify_owner = NULL;
        } else {
            s->gdn_verify_pending = 0;
            if (s->e && s->e->gdn_verify_owner == s) s->e->gdn_verify_owner = NULL;
        }
    }
    s->mtp_pend_n = 0;
    int max_mtp = target_pos > 0 ? target_pos - 1 : 0;
    if (s->mtp_pos > max_mtp) s->mtp_pos = max_mtp;
    if (s->mtp_draft0_pos + 1 != s->mtp_pos) { s->mtp_draft0_tok = -1; s->mtp_draft0_pos = -1; }
    lfm_dspark_state_rollback(s->dspark, target_pos);
    if (s->image_width && target_pos <= s->image_start)
        s->image_start = s->image_width = s->image_height = 0;
    s->pos = target_pos;
}

void lfm_session_rollback(lfm_session *s, int target_pos, const float *saved_conv) {
    lfm_engine *e = s ? s->e : NULL;
    double start = e && e->prof_on ? prof_now() : 0;
    lfm_session_rollback_impl(s, target_pos, saved_conv);
    if (e && e->prof_on) e->mtp_prof.rollback_wall += prof_now() - start;
}

size_t lfm_session_conv_bytes(const lfm_session *s) {
    if (!s || !s->e || !s->e->m) return 0;
    return conv_state_bytes(s) + gdn_conv_bytes(s) + ple_conv_bytes(s);
}

int lfm_prompt_lookup_draft(const int32_t *tokens, int n, int ngram, int max_draft, int32_t *draft_out) {
    if (n < ngram + 1 || ngram <= 0 || max_draft <= 0 || !tokens || !draft_out) return 0;
    const int32_t *target = tokens + n - ngram;
    int best_match = -1;

    for (int i = n - ngram - 1; i >= 0; i--) {
        int match = 1;
        for (int k = 0; k < ngram; k++) {
            if (tokens[i + k] != target[k]) {
                match = 0;
                break;
            }
        }
        if (match) {
            best_match = i + ngram;
            break;
        }
    }

    if (best_match < 0) return 0;

    int avail = n - best_match;
    int cnt = avail < max_draft ? avail : max_draft;
    for (int k = 0; k < cnt; k++) {
        draft_out[k] = tokens[best_match + k];
    }
    return cnt;
}

/* ---------- MTP forward & speculative helpers ---------- */
static int mtp_ensure_h_buf(lfm_session *s, int need) {
    if (need <= s->mtp_h_cap && s->mtp_h_buf) return 0;
    const int H = mtp_h_dim(s->e->m);
    int ncap = s->mtp_h_cap ? s->mtp_h_cap : (s->e->B + 32);
    while (ncap < need) ncap *= 2;
    float *nb = realloc(s->mtp_h_buf, (size_t)ncap * (size_t)H * sizeof(float));
    if (!nb) return -1;
    s->mtp_h_buf = nb;
    s->mtp_h_cap = ncap;
    return 0;
}


static void mtp_init_inv_freq(double *dst, int head_dim, int rd, float base, const float *rope_freqs) {
    for (int j = 0; j < head_dim / 2; j++) {
        float rf = rope_freqs ? rope_freqs[j] : 1.0f;
        if (!(rf > 0.0f)) rf = 1.0f;
        dst[j] = (j < rd / 2) ? (pow((double)base, -2.0 * j / rd) / (double)rf) : 0.0;
    }
}

static void mtp_build_qwen35_cfg(const lfm_model *m, lfm_config *mc) {
    const lfm_mtp *mtp = &m->mtp;
    *mc = m->cfg;
    mc->n_layer = 1;
    mc->kind[0] = L_ATTN;
    mc->window[0] = 0;
    mc->kv_head[0] = mtp->kv_head[0];
    mc->head_dim_l[0] = mtp->head_dim[0];
    mc->n_kv_head = mtp->kv_head[0];
    mc->head_dim = mtp->head_dim[0];
    mc->rope_dim = mtp->rope_dim[0];
    mc->rope_base = mtp->rope_base[0];
    mc->q_gate[0] = mtp->q_gate[0];
    mc->ffn_act = mtp->ffn_act;
    mc->attn_scale = mtp->attn_scale[0];
    mc->final_logit_softcap = 0.0f;
}

static void mtp_build_gemma4_cfg(const lfm_model *m, lfm_config *mc) {
    const lfm_mtp *mtp = &m->mtp;
    memset(mc, 0, sizeof *mc);
    mc->arch = ARCH_GEMMA4;
    mc->n_layer = mtp->n_layers;
    mc->n_embd = mtp->n_embd;
    mc->n_ff = mtp->n_ff;
    mc->n_vocab = m->cfg.n_vocab;
    mc->n_head = mtp->n_head;
    mc->n_kv_head = mtp->kv_head[0];
    mc->head_dim = mtp->head_dim[0];
    mc->eps = mtp->eps;
    mc->ffn_act = mtp->ffn_act;
    mc->attn_scale = 1.0f;
    mc->final_logit_softcap = 0.0f;
    for (int l = 0; l < mtp->n_layers; l++) {
        mc->kind[l] = L_ATTN;
        mc->window[l] = mtp->window[l];
        mc->kv_head[l] = mtp->kv_head[l];
        mc->head_dim_l[l] = mtp->head_dim[l];
        if (mtp->window[l]) {
            mc->rope_dim_swa = mtp->rope_dim[l];
            mc->rope_base_swa = mtp->rope_base[l];
        } else {
            mc->rope_dim = mtp->rope_dim[l];
            mc->rope_base = mtp->rope_base[l];
        }
    }
}

static int mtp_run_qwen35(lfm_session *s, const int32_t *tok, const float *h_prev, int n,
                          int pos0, float *logits, float *h_next_out) {
    if (n < 1) return 0;
    if (mtp_reserve_kv(s, pos0 + n)) return -1;
    lfm_engine *e = s->e;
    double prof_start = e->prof_on ? prof_now() : 0;
    const lfm_model *m = e->m;
    const lfm_mtp *mtp = &m->mtp;
    const int E = mtp->n_embd, FF = mtp->n_ff;
    lfm_config mc;
    mtp_build_qwen35_cfg(m, &mc);
    const lfm_layer *L = &mtp->layer[0];
    const int kv_l = mtp->kv_head[0], d_l = mtp->head_dim[0];
    const int hd_l = mtp->n_head * d_l, kvd_l = kv_l * d_l;
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];
    pool_set_spin(e->pool, 1);

    for (int off = 0; off < n; off += e->B) {
        int cn = n - off < e->B ? n - off : e->B;
        fw_t mf = { 0 };
        mf.e = e; mf.s = s; mf.m = m; mf.c = &mc; mf.n = cn; mf.pos0 = pos0 + off;
        mf.L = L; mf.layer = 0;
        mf.kc_override = s->mtp_kc; mf.vc_override = s->mtp_vc; mf.kv_cap_override = s->mtp_cap;
        mf.ifreq_override = s->mtp_inv_freq;
        mf.no_had = (L->q.had_block == 0);

        ops_embed_to(m, tok + off, cn, 1.0f, b0, E);
        for (int t = 0; t < cn; t++) {
            float *row = b3 + (size_t)t * (2 * E);
            ops_rmsnorm(b0 + (size_t)t * E, mtp->enorm, row, E, mc.eps);
            ops_rmsnorm(h_prev + (size_t)(off + t) * E, mtp->hnorm, row + E, E, mc.eps);
        }
        ops_quant(&mf, b3, 2 * E, 2 * E);
        mm_task tp[] = { { &mtp->eh_proj, e->x, E } };
        ops_mm(&mf, tp, 1);

        ops_norm_quant(&mf, e->x, E, L->attn_norm);
        const int q_mult = mc.q_gate[0] ? 2 : 1;
        mm_task t1[3] = { { &L->q, b0, q_mult * hd_l }, { &L->k, b1, kvd_l }, { &L->v, b2, kvd_l } };
        ops_mm(&mf, t1, 3);
        float *q_ptr = b0;
        const float *g_in = NULL;
        int ld_gate = mc.n_head;
        if (mc.q_gate[0]) {
            ops_split_q_gate(&mf, b0, b3, hd_l);
            q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
        }
        ops_qk_prep(&mf, q_ptr, b1, b2);
        ops_attention_ex(&mf, q_ptr, g_in, ld_gate, b2);
        ops_quant(&mf, b2, hd_l, hd_l);
        mm_task t2[] = { { &L->o, b0, E } };
        ops_mm(&mf, t2, 1);
        const float *post_op_w = L->ffn_norm ? L->post_attn_norm : NULL;
        const float *ffn_in_w  = L->ffn_norm ? L->ffn_norm : L->post_attn_norm;
        ops_postnorm_res(&mf, b0, E, post_op_w);

        ops_norm_quant(&mf, e->x, E, ffn_in_w);
        mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
        ops_mm(&mf, t3, 2);
        ops_act_mul_quant(&mf, b0, b1, FF, mc.ffn_act);
        mm_task t4[] = { { &L->ffn_down, b2, E } };
        ops_mm(&mf, t4, 1);
        ops_postnorm_res(&mf, b2, E, L->post_ffn_norm);

        if (off + cn == n) {
            if (h_next_out)
                ops_rmsnorm(e->x + (size_t)(cn - 1) * E, mtp->shared_head_norm, h_next_out, E, mc.eps);
            if (logits) {
                mf.head_w = m->output_w;
                mf.head_qm = &m->output_qm;
                mf.head_type = m->output_type;
                mf.head_norm = mtp->shared_head_norm;
                double head_start = e->prof_on ? prof_now() : 0;
                ops_head(&mf, logits);
                if (e->prof_on) e->mtp_prof.qwen_head += prof_now() - head_start;
            }
        }
    }
    if (e->prof_on) { e->mtp_prof.qwen_total += prof_now() - prof_start; if (n <= 16) e->mtp_prof.qwen_batch[n]++; }
    return 0;
}

static int mtp_run_qwen4exp(lfm_session *s, const int32_t *tok, const float *h_prev, int n,
                            int pos0, float *logits, float *h_next_out) {
    if (n < 1) return 0;
    if (mtp_reserve_kv(s, pos0 + n)) return -1;
    lfm_engine *e = s->e;
    double prof_start = e->prof_on ? prof_now() : 0;
    const lfm_model *m = e->m;
    const lfm_mtp *mtp = &m->mtp;
    const lfm_config *c = &m->cfg;
    const int E = mtp->n_embd, hc = c->hc_count, hc_dim = hc * E;
    lfm_config mc = *c;
    mc.n_layer = 1;
    mc.kind[0] = L_ATTN;
    mc.window[0] = 0;
    mc.kv_head[0] = mtp->kv_head[0];
    mc.head_dim_l[0] = mtp->head_dim[0];
    mc.n_kv_head = mtp->kv_head[0];
    mc.head_dim = mtp->head_dim[0];
    mc.rope_dim = mtp->rope_dim[0];
    mc.rope_base = mtp->rope_base[0];
    mc.q_gate[0] = mtp->q_gate[0];
    mc.ffn_act = mtp->ffn_act;
    mc.attn_scale = mtp->attn_scale[0];
    mc.final_logit_softcap = 0.0f;

    const lfm_layer *L = &mtp->layer[0];
    const int kv_l = mtp->kv_head[0], d_l = mtp->head_dim[0];
    const int hd_l = mtp->n_head * d_l, kvd_l = kv_l * d_l;
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];
    pool_set_spin(e->pool, 1);

    for (int off = 0; off < n; off += e->B) {
        int cn = n - off < e->B ? n - off : e->B;
        const size_t ws_hc  = (size_t)cn * (2 * hc_dim + mc.hc_low_rank + hc);
        const size_t ws_qsa = (size_t)cn * (mc.indexer_n_head * mc.indexer_head_dim + mc.indexer_head_dim)
                            + (size_t)(pos0 + off + cn + 64) * 3;
        const size_t ws_moe = (size_t)cn * (mc.n_expert + mc.n_expert_used * 2 + 2 * mc.n_ff_shared + E)
                            + (size_t)cn * mc.n_expert_used * (size_t)(mc.n_ff_exp / QK + 1) * ((sizeof(block_q8) + 3) / 4)
                            + (e->fp16 ? (size_t)cn * mc.n_expert_used * mc.n_ff_exp : (size_t)mc.n_ff_exp);
        size_t ws_max = ws_hc > ws_qsa ? ws_hc : ws_qsa;
        if (ws_moe > ws_max) ws_max = ws_moe;
        const size_t need_floats = (size_t)cn * (hc_dim + E + E + hc) + ws_max;
        const size_t need_bytes = need_floats * sizeof(float);
        if (ensure_q4_buf(e, need_bytes) != 0) return -1;
        float *res_hc    = e->q4_buf;
        float *cur       = res_hc + (size_t)cn * hc_dim;
        float *block_out = cur + (size_t)cn * E;
        float *inject    = block_out + (size_t)cn * E;
        float *ws        = inject + (size_t)cn * hc;

        fw_t mf = { 0 };
        mf.e = e; mf.s = s; mf.m = m; mf.c = &mc; mf.n = cn; mf.pos0 = pos0 + off;
        mf.L = L; mf.layer = 0;
        mf.kc_override = s->mtp_kc; mf.vc_override = s->mtp_vc; mf.kv_cap_override = s->mtp_cap;
        mf.ifreq_override = s->mtp_inv_freq;
        mf.idx_k_raw_override = s->mtp_idx_k_raw;
        mf.idx_k_pool_override = s->mtp_idx_k_pool;
        mf.no_had = 1;

        ops_embed_to(m, tok + off, cn, 1.0f, b0, E);
        for (int t = 0; t < cn; t++)
            ops_rmsnorm(b0 + (size_t)t * E, mtp->enorm, cur + (size_t)t * E, E, mc.eps);
        for (int s_i = 0; s_i < hc; s_i++) {
            for (int t = 0; t < cn; t++) {
                float *row = b3 + (size_t)t * (2 * E);
                memcpy(row, cur + (size_t)t * E, (size_t)E * sizeof(float));
                ops_rmsnorm(h_prev + ((size_t)(off + t) * hc + s_i) * E,
                            mtp->hnorm + (size_t)s_i * E, row + E, E, mc.eps);
            }
            ops_quant(&mf, b3, 2 * E, 2 * E);
            mm_task tp[] = { { &mtp->eh_proj, b1, E } };
            ops_mm(&mf, tp, 1);
            for (int t = 0; t < cn; t++)
                memcpy(res_hc + ((size_t)t * hc + s_i) * E, b1 + (size_t)t * E, (size_t)E * sizeof(float));
        }

        ops_q4_hc_mix(&mf, res_hc, L->hc_attn_norm,
                      &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                      cur, inject, ws);
        ops_quant(&mf, cur, E, E);
        const int q_mult = mc.q_gate[0] ? 2 : 1;
        mm_task t1[3] = { { &L->q, b0, q_mult * hd_l }, { &L->k, b1, kvd_l }, { &L->v, b2, kvd_l } };
        ops_mm(&mf, t1, 3);
        float *q_ptr = b0;
        const float *g_in = NULL;
        if (mc.q_gate[0]) {
            ops_split_q_gate(&mf, b0, b3, hd_l);
            q_ptr = b3; g_in = b0;
        }
        ops_qk_prep(&mf, q_ptr, b1, b2);
        if (mc.indexer_kpool > 0)
            ops_q4_qsa_attention(&mf, cur, q_ptr, g_in, b2, ws);
        else
            ops_attention_ex(&mf, q_ptr, g_in, mc.q_gate[0] ? 2 * hd_l : mc.n_head, b2);
        ops_quant(&mf, b2, hd_l, hd_l);
        mm_task t2[] = { { &L->o, block_out, E } };
        ops_mm(&mf, t2, 1);
        ops_q4_hc_combine(&mf, res_hc, block_out, inject);

        ops_q4_hc_mix(&mf, res_hc, L->hc_ffn_norm,
                      &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                      cur, inject, ws);
        ops_q4_moe(&mf, cur, block_out, ws);
        ops_q4_hc_combine(&mf, res_hc, block_out, inject);

        if (off + cn == n) {
            const float *last_res = res_hc + (size_t)(cn - 1) * hc_dim;
            if (h_next_out)
                memcpy(h_next_out, last_res, (size_t)hc_dim * sizeof(float));
            if (logits) {
                fw_t hf = mf;
                hf.n = 1;
                ops_q4_hc_mix(&hf, last_res, mtp->hc_head_norm, NULL, &mtp->hc_head_down, NULL, &mtp->hc_head_up,
                              e->x, NULL, ws);
                hf.head_w = m->output_w;
                hf.head_qm = &m->output_qm;
                hf.head_type = m->output_type;
                hf.head_norm = NULL;
                double head_start = e->prof_on ? prof_now() : 0;
                ops_head(&hf, logits);
                if (e->prof_on) e->mtp_prof.qwen_head += prof_now() - head_start;
            }
        }
    }
    if (e->prof_on) { e->mtp_prof.qwen_total += prof_now() - prof_start; if (n <= 16) e->mtp_prof.qwen_batch[n]++; }
    return 0;
}

static int mtp_run_nextn(lfm_session *s, const int32_t *tok, const float *h_prev, int n,
                         int pos0, float *logits, float *h_next_out) {
    if (s->e->m->mtp.kind == LFM_MTP_QWEN4EXP_NEXTN)
        return mtp_run_qwen4exp(s, tok, h_prev, n, pos0, logits, h_next_out);
    return mtp_run_qwen35(s, tok, h_prev, n, pos0, logits, h_next_out);
}


static void mtp_post_proj_gemma4(lfm_session *s, float *h_next_out) {
    lfm_engine *e = s->e;
    const lfm_model *m = e->m;
    const lfm_mtp *mtp = &m->mtp;
    const int E = mtp->n_embd, E_tr = mtp->n_embd_out;
    lfm_config mc = m->cfg;
    mc.n_embd = E;
    fw_t mf = { 0 };
    mf.e = e; mf.s = s; mf.m = m; mf.c = &mc; mf.n = 1;
    if (!e->fp16 && (mtp->output_type == GT_Q8_0 || mtp->output_type == GT_Q4_0 ||
                      mtp->output_type == GT_Q4_1 || mtp->output_type == GT_Q5_K)) {
        memcpy(e->qa, e->hq, sizeof(block_q8) * (size_t)(E / QK));
        mf.qstride = E / QK;
    } else {
        ops_quant(&mf, e->hlast, E, E);
    }
    mm_task tpost[] = { { &mtp->post_proj, h_next_out, E_tr } };
    ops_mm(&mf, tpost, 1);
}

static int mtp_step_gemma4(lfm_session *s, int32_t tok, const float *h_prev, int pos_q,
                           int kv_limit, float *logits, float *h_next_out) {
    lfm_engine *e = s->e;
    const lfm_model *m = e->m;
    const lfm_mtp *mtp = &m->mtp;
    const int E_tr = mtp->n_embd_out, E = mtp->n_embd, FF = mtp->n_ff;
    if (s->mtp_trunk_swa_l < 0 || s->mtp_trunk_glob_l < 0) return -1;
    lfm_config mc;
    mtp_build_gemma4_cfg(m, &mc);
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];
    pool_set_spin(e->pool, 1);

    fw_t mf = { 0 };
    mf.e = e; mf.s = s; mf.m = m; mf.c = &mc; mf.n = 1; mf.pos0 = pos_q;

    double mtp_t = e->prof_on ? prof_now() : 0;
    ops_embed_to(m, &tok, 1, mtp->embd_scale, b3, E_tr);
    memcpy(b3 + E_tr, h_prev, sizeof(float) * (size_t)E_tr);
    ops_quant(&mf, b3, 2 * E_tr, 2 * E_tr);
    mm_task tp[] = { { &mtp->pre_proj, e->x, E } };
    ops_mm(&mf, tp, 1);

    for (int l = 0; l < mtp->n_layers; l++) {
        const lfm_layer *L = &mtp->layer[l];
        mf.L = L; mf.layer = l;
        const int is_swa = mtp->window[l] > 0;
        const int tl = is_swa ? s->mtp_trunk_swa_l : s->mtp_trunk_glob_l;
        const int a = s->attn_idx[tl];
        mf.kc_override = s->kc[a]; mf.vc_override = s->vc[a]; mf.kv_cap_override = s->cap_a[a];
        mf.kv_readonly = 1; mf.kv_limit = kv_limit;
        mf.ifreq_override = is_swa ? s->mtp_inv_freq_swa : s->mtp_inv_freq;

        ops_norm_quant(&mf, e->x, E, L->attn_norm);
        const int hd_l = mtp->n_head * mtp->head_dim[l];
        mm_task t1[] = { { &L->q, b0, hd_l } };
        ops_mm(&mf, t1, 1);
        ops_qk_prep(&mf, b0, NULL, NULL);
        ops_attention_ex(&mf, b0, NULL, mtp->n_head, b2);
        ops_quant(&mf, b2, hd_l, hd_l);
        mm_task t2[] = { { &L->o, b0, E } };
        ops_mm(&mf, t2, 1);
        ops_postnorm_res(&mf, b0, E, L->post_attn_norm);

        ops_norm_quant(&mf, e->x, E, L->ffn_norm);
        block_q8 *saved_qa = e->qa;
        const int saved_stride = mf.qstride;
        if (e->mtp_fused_ffn && ops_ffn_gate_up_quant(&mf, &L->ffn_gate, &L->ffn_up,
                                 mc.ffn_act, (block_q8 *)b0) == 0) {
            e->qa = (block_q8 *)b0;
        } else {
            mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
            ops_mm(&mf, t3, 2);
            ops_act_mul_quant(&mf, b0, b1, FF, mc.ffn_act);
        }
        mm_task t4[] = { { &L->ffn_down, b2, E } };
        ops_mm(&mf, t4, 1);
        e->qa = saved_qa;
        mf.qstride = saved_stride;
        const float out_scale = L->out_scale ? *L->out_scale : 1.0f;
        ops_postnorm_res_scale(&mf, b2, E, L->post_ffn_norm, out_scale);
    }

    if (e->prof_on) { e->mtp_prof.assistant += prof_now() - mtp_t; mtp_t = prof_now(); }
    mf.head_w = mtp->output_w;
    mf.head_qm = &mtp->output_qm;
    mf.head_type = mtp->output_type;
    mf.head_norm = mtp->out_norm;
    ops_head(&mf, logits);
    if (e->prof_on) e->mtp_prof.assistant_head += prof_now() - mtp_t;

    if (h_next_out) {
        mtp_post_proj_gemma4(s, h_next_out);
    }
    return 0;
}


void lfm_session_set_mtp(lfm_session *s, int enable) {
    if (!s || !s->e || !s->e->m) return;
    const lfm_model *m = s->e->m;
    const lfm_mtp *mtp = &m->mtp;
    if (!enable || mtp->kind == LFM_MTP_NONE) { s->mtp_on = 0; return; }
    const int H = mtp_h_dim(m);
    if (!s->mtp_pending_h) s->mtp_pending_h = calloc((size_t)H, sizeof(float));
    if (!s->mtp_pending_h || mtp_ensure_h_buf(s, s->e->B + 32)) return;

    s->mtp_trunk_swa_l = -1;
    s->mtp_trunk_glob_l = -1;
    if (mtp_is_nextn(m)) {
        mtp_init_inv_freq(s->mtp_inv_freq, mtp->head_dim[0], mtp->rope_dim[0], mtp->rope_base[0], NULL);
        if (mtp_reserve_kv(s, s->cap > 0 ? s->cap : 256)) return;
    } else if (mtp->kind == LFM_MTP_GEMMA4_AST) {
        int swa_idx = -1, glob_idx = -1;
        for (int l = 0; l < mtp->n_layers; l++) {
            if (mtp->window[l] > 0 && swa_idx < 0) swa_idx = l;
            if (mtp->window[l] == 0 && glob_idx < 0) glob_idx = l;
        }
        if (swa_idx >= 0)
            mtp_init_inv_freq(s->mtp_inv_freq_swa, mtp->head_dim[swa_idx], mtp->rope_dim[swa_idx],
                              mtp->rope_base[swa_idx], NULL);
        if (glob_idx >= 0)
            mtp_init_inv_freq(s->mtp_inv_freq, mtp->head_dim[glob_idx], mtp->rope_dim[glob_idx],
                              mtp->rope_base[glob_idx], mtp->rope_freqs);
        for (int l = m->cfg.n_layer - 1; l >= 0; l--) {
            if (m->cfg.kind[l] != L_ATTN) continue;
            if (m->cfg.window[l] > 0 && s->mtp_trunk_swa_l < 0 && swa_idx >= 0 &&
                lfm_layer_kv_head(&m->cfg, l) == mtp->kv_head[swa_idx] &&
                lfm_layer_head_dim(&m->cfg, l) == mtp->head_dim[swa_idx]) {
                s->mtp_trunk_swa_l = l;
            }
            if (m->cfg.window[l] == 0 && s->mtp_trunk_glob_l < 0 && glob_idx >= 0 &&
                lfm_layer_kv_head(&m->cfg, l) == mtp->kv_head[glob_idx] &&
                lfm_layer_head_dim(&m->cfg, l) == mtp->head_dim[glob_idx]) {
                s->mtp_trunk_glob_l = l;
            }
        }
        if (s->mtp_trunk_swa_l < 0 || s->mtp_trunk_glob_l < 0) return;
    }
    s->mtp_draft0_tok = -1;
    s->mtp_draft0_pos = -1;
    s->mtp_on = 1;
}

int lfm_session_has_mtp(const lfm_session *s) {
    return s && s->mtp_on && s->e && s->e->m && s->e->m->mtp.kind != LFM_MTP_NONE;
}

int lfm_mtp_default_draft(const lfm_model *m) {
    if (!m || m->mtp.kind == LFM_MTP_NONE) return 0;
    const lfm_arch_profile *prof = lfm_arch_profile_for(m);
    if (m->had_block > 0 && m->mtp.kind == LFM_MTP_QWEN35_NEXTN) return prof->mtp_default_draft;
    if (m->mtp.predict_layers > 0) return m->mtp.predict_layers;
    return prof->mtp_default_draft > 0 ? prof->mtp_default_draft : 1;
}

static int lfm_mtp_draft_impl(lfm_session *s, int32_t last_tok, int max_draft, float p_min, int32_t *draft_out) {
    if (!lfm_session_has_mtp(s) || !s->mtp_has_pending || s->pos <= 0 || !draft_out || max_draft <= 0) return 0;
    const lfm_model *m = s->e->m;
    const int V = m->cfg.n_vocab, H = mtp_h_dim(m);
    if (last_tok < 0 || last_tok >= V) return 0;
    if (!s->mtp_logits) {
        s->mtp_logits = malloc(sizeof(float) * (size_t)V);
        if (!s->mtp_logits) return 0;
    }
    if (mtp_ensure_h_buf(s, 2)) return 0;
    float *h_step_a = s->mtp_h_buf;
    float *h_step_b = s->mtp_h_buf + H;
    const int base_pos = s->pos;

    int cnt = 0;
    int32_t cur_tok = last_tok;
    const float *cur_h = s->mtp_pending_h;

    for (int k = 0; k < max_draft; k++) {
        float *next_h = (k + 1 < max_draft) ? ((k & 1) ? h_step_a : h_step_b) : NULL;
        int rc = 0;
        if (mtp_is_nextn(m)) {
            if (k == 0 && s->mtp_pend_n > 0) {
                int batch_n = s->mtp_pend_n + 1;
                if (s->mtp_pos + batch_n > s->ctx) {
                    mtp_flush_pending(s);
                    break;
                }
                if (mtp_ensure_pend_buf(s, batch_n) != 0) break;
                s->mtp_pend_toks[s->mtp_pend_n] = cur_tok;
                memcpy(s->mtp_pend_h + (size_t)s->mtp_pend_n * H, cur_h, sizeof(float) * (size_t)H);
                int step_pos = s->mtp_pos;
                rc = mtp_run_nextn(s, s->mtp_pend_toks, s->mtp_pend_h, batch_n, step_pos, s->mtp_logits, next_h);
                s->mtp_pend_n = 0;
                if (rc != 0) break;
                s->mtp_draft0_tok = cur_tok;
                s->mtp_draft0_pos = step_pos + batch_n - 1;
                s->mtp_pos = step_pos + batch_n;
            } else {
                if (s->mtp_pos >= s->ctx) break;
                int step_pos = s->mtp_pos;
                rc = mtp_run_nextn(s, &cur_tok, cur_h, 1, step_pos, s->mtp_logits, next_h);
                if (rc != 0) break;
                if (k == 0) { s->mtp_draft0_tok = cur_tok; s->mtp_draft0_pos = step_pos; }
                s->mtp_pos = step_pos + 1;
            }
        } else {
            rc = mtp_step_gemma4(s, cur_tok, cur_h, base_pos, base_pos, s->mtp_logits, NULL);
            if (rc != 0) break;
        }

        double select_start = s->e->prof_on ? prof_now() : 0;
        int best = 0;
        float mx = s->mtp_logits[0];
#if defined(__AVX2__)
        {
            const float *lg = s->mtp_logits;
            __m256 m0 = _mm256_set1_ps(mx), m1 = m0, m2 = m0, m3 = m0;
            int i = 0;
            for (; i + 32 <= V; i += 32) {
                m0 = _mm256_max_ps(m0, _mm256_loadu_ps(lg + i));
                m1 = _mm256_max_ps(m1, _mm256_loadu_ps(lg + i + 8));
                m2 = _mm256_max_ps(m2, _mm256_loadu_ps(lg + i + 16));
                m3 = _mm256_max_ps(m3, _mm256_loadu_ps(lg + i + 24));
            }
            m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            __m128 h = _mm_max_ps(_mm256_castps256_ps128(m0), _mm256_extractf128_ps(m0, 1));
            h = _mm_max_ps(h, _mm_movehl_ps(h, h));
            h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
            mx = _mm_cvtss_f32(h);
            for (; i < V; i++) if (lg[i] > mx) mx = lg[i];
            __m256 vmx = _mm256_set1_ps(mx);
            for (i = 0; i + 8 <= V; i += 8) {
                int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lg + i), vmx, _CMP_EQ_OQ));
                if (mask) { best = i + __builtin_ctz(mask); break; }
            }
            if (i + 8 > V) {
                for (; i < V; i++) if (lg[i] == mx) { best = i; break; }
            }
        }
#else
        for (int i = 1; i < V; i++) {
            if (s->mtp_logits[i] > mx) { mx = s->mtp_logits[i]; best = i; }
        }
#endif
        if (p_min > 0.0f) {
            double sum = 0.0;
            const double inv_pmin = 1.0 / (double)p_min;
#if defined(__AVX2__)
            const float *lg = s->mtp_logits;
            const __m256 vth = _mm256_set1_ps(mx - 20.0f);
            int i = 0;
            for (; i + 8 <= V; i += 8) {
                int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lg + i), vth, _CMP_GT_OQ));
                if (mask) {
                    while (mask) {
                        int bit = __builtin_ctz(mask);
                        mask &= mask - 1;
                        sum += exp((double)(lg[i + bit] - mx));
                    }
                    if (sum > inv_pmin) break;
                }
            }
            if (sum <= inv_pmin) {
                for (; i < V; i++) {
                    float d = lg[i] - mx;
                    if (d > -20.0f) sum += exp((double)d);
                    if (sum > inv_pmin) break;
                }
            }
#else
            for (int i = 0; i < V; i++) {
                float d = s->mtp_logits[i] - mx;
                if (d > -20.0f) sum += exp((double)d);
                if (sum > inv_pmin) break;
            }
#endif
            if ((1.0 / sum) < (double)p_min) {
                if (s->e->prof_on) s->e->mtp_prof.selection += prof_now() - select_start;
                break;
            }
        }
        if (s->e->prof_on) s->e->mtp_prof.selection += prof_now() - select_start;
        draft_out[cnt++] = best;
        if (m->mtp.kind == LFM_MTP_GEMMA4_AST && next_h != NULL) {
            mtp_post_proj_gemma4(s, next_h);
        }
        cur_tok = best;
        cur_h = next_h;
    }
    if (s->e->prof_on) { s->e->mtp_prof.drafts++; s->e->mtp_prof.draft_tokens += cnt; }
    return cnt;
}

int lfm_mtp_draft(lfm_session *s, int32_t last_tok, int max_draft, float p_min, int32_t *draft_out) {
    lfm_engine *e = s ? s->e : NULL;
    double start = e && e->prof_on ? prof_now() : 0;
    int rc = lfm_mtp_draft_impl(s, last_tok, max_draft, p_min, draft_out);
    if (e && e->prof_on) e->mtp_prof.draft_wall += prof_now() - start;
    return rc;
}

static void lfm_mtp_on_accept_impl(lfm_session *s, const int32_t *tokens, int n_accept) {
    if (!lfm_session_has_mtp(s) || !tokens || n_accept < 1 || s->mtp_h_n < n_accept) return;
    lfm_engine *e = s->e;
    if (e->prof_on) { e->mtp_prof.accepts++; e->mtp_prof.accepted_tokens += n_accept - 1; }
    const lfm_model *m = e->m;
    const int H = mtp_h_dim(m);

    if (mtp_is_nextn(m)) {
        s->mtp_pend_n = 0;
        const int start_trunk_pos = s->pos - n_accept;
        const int base_mtp_pos = start_trunk_pos > 0 ? start_trunk_pos - 1 : 0;
        int start_i = 0;
        if (s->mtp_draft0_tok == tokens[0] && s->mtp_draft0_pos == base_mtp_pos &&
            s->mtp_pos >= base_mtp_pos + 1) {
            s->mtp_pos = base_mtp_pos + 1;
            start_i = 1;
        } else {
            s->mtp_pos = base_mtp_pos;
            start_i = (start_trunk_pos == 0) ? 1 : 0;
        }
        int rem = n_accept - start_i;
        if (rem > 0) {
            if (mtp_ensure_pend_buf(s, rem + 1)) return;
            memcpy(s->mtp_pend_toks, tokens + start_i, (size_t)rem * sizeof(int32_t));
            if (start_i == 0) {
                memcpy(s->mtp_pend_h, s->mtp_pending_h, sizeof(float) * (size_t)H);
                if (rem > 1)
                    memcpy(s->mtp_pend_h + H, s->mtp_h_buf, sizeof(float) * (size_t)(rem - 1) * H);
            } else {
                memcpy(s->mtp_pend_h, s->mtp_h_buf + (size_t)(start_i - 1) * H, sizeof(float) * (size_t)rem * H);
            }
            s->mtp_pend_n = rem;
            memcpy(s->mtp_pending_h, s->mtp_h_buf + (size_t)(n_accept - 1) * H, sizeof(float) * (size_t)H);
            s->mtp_has_pending = 1;
            s->mtp_draft0_tok = -1; s->mtp_draft0_pos = -1; s->mtp_h_n = 0;
            return;
        }
    }
    memcpy(s->mtp_pending_h, s->mtp_h_buf + (size_t)(n_accept - 1) * H, sizeof(float) * (size_t)H);
    s->mtp_has_pending = 1;
    s->mtp_draft0_tok = -1;
    s->mtp_draft0_pos = -1;
    s->mtp_h_n = 0;
}

void lfm_mtp_on_accept(lfm_session *s, const int32_t *tokens, int n_accept) {
    lfm_engine *e = s ? s->e : NULL;
    double start = e && e->prof_on ? prof_now() : 0;
    lfm_mtp_on_accept_impl(s, tokens, n_accept);
    if (e && e->prof_on) e->mtp_prof.accept_wall += prof_now() - start;
}

int lfm_session_attach_dspark(lfm_session *s, const lfm_dspark_model *dm) {
    if (!s || !s->e || !s->e->m) return -1;
    lfm_dspark_state_free(s->dspark);
    s->dspark = NULL;
    s->dspark_tap_pos0 = 0;
    s->dspark_tap_n = 0;
    if (!dm) return 0;
    const lfm_config *c = &s->e->m->cfg;
    if (dm->n_embd != c->n_embd) return -1;
    for (int k = 0; k < dm->n_target_layers; k++) {
        if (dm->target_layers[k] < 0 || dm->target_layers[k] > c->n_layer) return -1;
    }
    s->dspark = lfm_dspark_state_new(dm, s->ctx);
    return s->dspark ? 0 : -1;
}

int lfm_session_has_dspark(const lfm_session *s) {
    return (s && s->dspark) ? 1 : 0;
}

int lfm_dspark_default_draft(const lfm_session *s) {
    if (!s || !s->dspark || !s->dspark->dm) return 0;
    int d = s->dspark->dm->block_size - 1;
    return d > 3 ? 3 : d;
}

void lfm_dspark_on_accept(lfm_session *s, int n_accept) {
    if (!s || !s->dspark || s->dspark_tap_n <= 0 || n_accept <= 0) return;
    int keep = n_accept < s->dspark_tap_n ? n_accept : s->dspark_tap_n;
    lfm_dspark_ingest_hidden(s, s->dspark->tap_buf, keep, s->dspark_tap_pos0);
    s->dspark_tap_n = 0;
}

/* ---------- checkpoints ---------- */
lfm_ckpt *lfm_ckpt_save(const lfm_session *s) {
    const size_t conv_bytes = conv_state_bytes(s);
    const size_t gc_bytes = gdn_conv_bytes(s), gm_bytes = gdn_mat_bytes(s), gdn_bytes = gc_bytes + gm_bytes;
    const size_t pc_bytes = ple_conv_bytes(s);
    size_t swa_bytes = 0;
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0 && s->cap_a[a] < s->ctx) {
            int cnt = s->pos < s->win_a[a] ? s->pos : s->win_a[a];
            swa_bytes += 2 * (size_t)cnt * s->kvd_a[a] * (size_t)s->kv_eb;
        }
    }
    const size_t mtp_h_bytes = (s->mtp_on && s->mtp_has_pending && s->mtp_pending_h)
                                   ? (size_t)mtp_h_dim(s->e->m) * sizeof(float) : 0;
    lfm_ckpt *k = malloc(sizeof *k + conv_bytes + gdn_bytes + pc_bytes + swa_bytes + mtp_h_bytes);
    if (!k) return NULL;
    k->pos = s->pos; k->kv_eb = s->kv_eb; k->hash = s->ph[s->pos];
    k->image_start = s->image_start;
    k->image_width = s->image_width;
    k->image_height = s->image_height;
    k->conv_bytes = conv_bytes; k->gdn_bytes = gdn_bytes; k->swa_bytes = swa_bytes;
    k->ple_conv_bytes = pc_bytes;
    k->mtp_pos = s->mtp_pos; k->mtp_has_pending = s->mtp_has_pending; k->mtp_h_bytes = mtp_h_bytes;
    if (conv_bytes > 0 && s->conv) memcpy(k->data, s->conv, conv_bytes);
    uint8_t *dst = k->data + conv_bytes;
    if (gc_bytes > 0 && s->gdn_conv) { memcpy(dst, s->gdn_conv, gc_bytes); dst += gc_bytes; }
    const float *gdn_src = (s->gdn_verify_pending && s->e && s->e->gdn_verify) ? s->e->gdn_verify : s->gdn;
    if (gm_bytes > 0 && gdn_src)      { memcpy(dst, gdn_src,      gm_bytes); dst += gm_bytes; }
    if (pc_bytes > 0 && s->ple_conv) { memcpy(dst, s->ple_conv, pc_bytes); dst += pc_bytes; }
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0 && s->cap_a[a] < s->ctx) {
            const size_t row_bytes = s->kvd_a[a] * (size_t)s->kv_eb;
            int cnt = s->pos < s->win_a[a] ? s->pos : s->win_a[a];
            int q0 = s->pos - cnt, cap_a = s->cap_a[a];
            const uint8_t *kc = s->kc[a], *vc = s->vc[a];
            for (int q = q0; q < s->pos; q++) {
                size_t off = (size_t)(q % cap_a) * row_bytes;
                memcpy(dst, kc + off, row_bytes); dst += row_bytes;
                memcpy(dst, vc + off, row_bytes); dst += row_bytes;
            }
        }
    }
    if (mtp_h_bytes > 0) memcpy(dst, s->mtp_pending_h, mtp_h_bytes);
    return k;
}
int lfm_ckpt_restore(lfm_session *s, const lfm_ckpt *k) {
    const size_t conv_bytes = conv_state_bytes(s);
    const size_t gc_bytes = gdn_conv_bytes(s), gm_bytes = gdn_mat_bytes(s), gdn_bytes = gc_bytes + gm_bytes;
    const size_t pc_bytes = ple_conv_bytes(s);
    if (!k || k->conv_bytes != conv_bytes || k->gdn_bytes != gdn_bytes ||
        k->ple_conv_bytes != pc_bytes || k->kv_eb != s->kv_eb ||
        k->pos > s->pos || s->ph[k->pos] != k->hash)
        return -1;
    s->gdn_verify_pending = 0;
    if (s->e && s->e->gdn_verify_owner == s) s->e->gdn_verify_owner = NULL;
    s->mtp_pend_n = 0;
    if (conv_bytes > 0 && s->conv) memcpy(s->conv, k->data, conv_bytes);
    const uint8_t *src = k->data + conv_bytes;
    if (gc_bytes > 0 && s->gdn_conv) { memcpy(s->gdn_conv, src, gc_bytes); src += gc_bytes; }
    if (gm_bytes > 0 && s->gdn)      { memcpy(s->gdn,      src, gm_bytes); src += gm_bytes; }
    if (pc_bytes > 0 && s->ple_conv) { memcpy(s->ple_conv, src, pc_bytes); src += pc_bytes; }
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0 && s->cap_a[a] < s->ctx) {
            const size_t row_bytes = s->kvd_a[a] * (size_t)s->kv_eb;
            int cnt = k->pos < s->win_a[a] ? k->pos : s->win_a[a];
            int q0 = k->pos - cnt, cap_a = s->cap_a[a];
            uint8_t *kc = s->kc[a], *vc = s->vc[a];
            for (int q = q0; q < k->pos; q++) {
                size_t off = (size_t)(q % cap_a) * row_bytes;
                memcpy(kc + off, src, row_bytes); src += row_bytes;
                memcpy(vc + off, src, row_bytes); src += row_bytes;
            }
        }
    }
    if (k->mtp_h_bytes > 0 && s->mtp_pending_h && k->mtp_h_bytes == (size_t)mtp_h_dim(s->e->m) * sizeof(float)) {
        memcpy(s->mtp_pending_h, src, k->mtp_h_bytes);
        s->mtp_has_pending = k->mtp_has_pending;
        s->mtp_pos = k->mtp_pos;
    } else {
        s->mtp_has_pending = 0;
        s->mtp_pos = k->pos > 0 ? k->pos - 1 : 0;
    }
    s->mtp_draft0_tok = -1;
    s->mtp_draft0_pos = -1;
    lfm_dspark_state_rollback(s->dspark, k->pos);
    s->dspark_tap_n = 0;
    s->image_start = k->image_start;
    s->image_width = k->image_width;
    s->image_height = k->image_height;
    s->pos = k->pos;
    return 0;
}

int lfm_ckpt_pos(const lfm_ckpt *k) { return k->pos; }
size_t lfm_ckpt_bytes(const lfm_ckpt *k) { return sizeof *k + k->conv_bytes + k->gdn_bytes + k->ple_conv_bytes + k->swa_bytes + k->mtp_h_bytes; }
void lfm_ckpt_free(lfm_ckpt *k) { free(k); }

/* ---------- benchmark helper ---------- */
static float rnd(uint64_t *st) {
    *st ^= *st << 13; *st ^= *st >> 7; *st ^= *st << 17;
    return (float)((*st >> 40) & 0xffff) / 65536.0f - 0.5f;
}
void lfm_session_fake_fill(lfm_session *s, int n, uint32_t seed) {
    if (n < 0 || n > s->ctx || session_reserve(s, n)) return;
    uint64_t st = 0x9e3779b97f4a7c15ull ^ seed;
    for (int a = 0; a < s->n_attn; a++) {
        const size_t kvd = s->kvd_a[a];
        int slots = n < s->cap_a[a] ? n : s->cap_a[a];
        if (s->kv_eb == 2) {
            uint16_t *kc = s->kc[a], *vc = s->vc[a];
            for (size_t i = 0; i < (size_t)slots * kvd; i++) {
                kc[i] = lf_f32_to_f16(rnd(&st));
                vc[i] = lf_f32_to_f16(rnd(&st));
            }
        } else {
            float *kc = s->kc[a], *vc = s->vc[a];
            for (size_t i = 0; i < (size_t)slots * kvd; i++) {
                kc[i] = rnd(&st);
                vc[i] = rnd(&st);
            }
        }
    }
    size_t cf = conv_state_bytes(s) / sizeof(float);
    for (size_t i = 0; i < cf; i++) s->conv[i] = rnd(&st) * 0.1f;
    size_t gcf = gdn_conv_bytes(s) / sizeof(float);
    for (size_t i = 0; i < gcf; i++) s->gdn_conv[i] = rnd(&st) * 0.1f;
    size_t gmf = gdn_mat_bytes(s) / sizeof(float);
    for (size_t i = 0; i < gmf; i++) s->gdn[i] = rnd(&st) * 0.01f;
    for (int i = 0; i < n; i++) s->ph[i + 1] = (s->ph[i] ^ (uint64_t)(i + 1 + seed)) * FNV_PRIME;
    s->pos = n;
}

/* ---------- sampling ---------- */
void lfm_sampler_init(lfm_sampler *sp, float temperature, int top_k, float top_p, float min_p,
                      float repeat_penalty, int penalty_last_n, uint64_t seed) {
    sp->temperature = temperature;
    sp->top_k = top_k;
    sp->top_p = top_p;
    sp->min_p = min_p;
    sp->repeat_penalty = repeat_penalty > 0.0f ? repeat_penalty : 1.0f;
    sp->penalty_last_n = penalty_last_n > 0 ? (penalty_last_n > LFM_SAMPLER_MAX_PREV ? LFM_SAMPLER_MAX_PREV : penalty_last_n) : 0;
    sp->rng = seed ? seed : 0x2545F4914F6CDD1Dull;
    sp->n_prev = 0;
    sp->prev_head = 0;
}

void lfm_sampler_accept(lfm_sampler *sp, int32_t token) {
    if (!sp || sp->penalty_last_n <= 0) return;
    sp->prev[sp->prev_head] = token;
    sp->prev_head = (sp->prev_head + 1) % LFM_SAMPLER_MAX_PREV;
    if (sp->n_prev < LFM_SAMPLER_MAX_PREV) sp->n_prev++;
}

void lfm_sampler_accept_many(lfm_sampler *sp, const int32_t *tokens, int n) {
    if (!sp || !tokens || n <= 0) return;
    for (int i = 0; i < n; i++) lfm_sampler_accept(sp, tokens[i]);
}

void lfm_sampler_reset(lfm_sampler *sp) {
    if (!sp) return;
    sp->n_prev = 0;
    sp->prev_head = 0;
}

int lfm_sample(lfm_sampler *sp, float *lg, int V) {
    /* 1. Apply repetition penalty on recent tokens */
    if (sp->repeat_penalty != 1.0f && sp->penalty_last_n > 0 && sp->n_prev > 0) {
        int n_check = sp->n_prev < sp->penalty_last_n ? sp->n_prev : sp->penalty_last_n;
        for (int i = 0; i < n_check; i++) {
            int idx = (sp->prev_head - 1 - i + LFM_SAMPLER_MAX_PREV) % LFM_SAMPLER_MAX_PREV;
            int32_t tok = sp->prev[idx];
            if (tok < 0 || tok >= V) continue;
            int seen = 0;
            for (int j = 0; j < i; j++) {
                int j_idx = (sp->prev_head - 1 - j + LFM_SAMPLER_MAX_PREV) % LFM_SAMPLER_MAX_PREV;
                if (sp->prev[j_idx] == tok) { seen = 1; break; }
            }
            if (seen) continue;
            if (lg[tok] <= 0.0f) {
                lg[tok] *= sp->repeat_penalty;
            } else {
                lg[tok] /= sp->repeat_penalty;
            }
        }
    }

    /* 2. Greedy sampling (temperature <= 0) */
    if (sp->temperature <= 0.0f) {
        int b = 0;
        float mx = lg[0];
#if defined(__AVX2__)
        {
            __m256 m0 = _mm256_set1_ps(mx), m1 = m0, m2 = m0, m3 = m0;
            int i = 0;
            for (; i + 32 <= V; i += 32) {
                m0 = _mm256_max_ps(m0, _mm256_loadu_ps(lg + i));
                m1 = _mm256_max_ps(m1, _mm256_loadu_ps(lg + i + 8));
                m2 = _mm256_max_ps(m2, _mm256_loadu_ps(lg + i + 16));
                m3 = _mm256_max_ps(m3, _mm256_loadu_ps(lg + i + 24));
            }
            m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            __m128 h = _mm_max_ps(_mm256_castps256_ps128(m0), _mm256_extractf128_ps(m0, 1));
            h = _mm_max_ps(h, _mm_movehl_ps(h, h));
            h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
            mx = _mm_cvtss_f32(h);
            for (; i < V; i++) if (lg[i] > mx) mx = lg[i];
            __m256 vmx = _mm256_set1_ps(mx);
            for (i = 0; i + 8 <= V; i += 8) {
                int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lg + i), vmx, _CMP_EQ_OQ));
                if (mask) { b = i + __builtin_ctz(mask); break; }
            }
            if (i + 8 > V) {
                for (; i < V; i++) if (lg[i] == mx) { b = i; break; }
            }
        }
#else
        for (int i = 1; i < V; i++) {
            if (lg[i] > mx) { mx = lg[i]; b = i; }
        }
#endif
        lfm_sampler_accept(sp, b);
        return b;
    }

    /* 3. Top-K candidate collection */
    int K = sp->top_k > 0 ? sp->top_k : 1024;
    if (K > 1024) K = 1024;
    if (K > V) K = V;
    int id[1024];
    float val[1024];
    int cnt = 0;
    for (int i = 0; i < V; i++) {
        float v = lg[i];
        if (cnt == K && v <= val[K - 1]) continue;
        int p = cnt < K ? cnt++ : K - 1;
        while (p > 0 && val[p - 1] < v) {
            val[p] = val[p - 1];
            id[p] = id[p - 1];
            p--;
        }
        val[p] = v;
        id[p] = i;
    }

    /* 4. Top-P (nucleus) cutoff */
    if (sp->top_p > 0.0f && sp->top_p < 1.0f && cnt > 1) {
        float mx = val[0], sum = 0.0f;
        float pr[1024];
        for (int i = 0; i < cnt; i++) {
            pr[i] = expf(val[i] - mx);
            sum += pr[i];
        }
        float acc = 0.0f;
        int lim = cnt;
        for (int i = 0; i < cnt; i++) {
            acc += pr[i] / sum;
            if (acc >= sp->top_p) {
                lim = i + 1;
                break;
            }
        }
        cnt = lim;
    }

    /* 5. Min-P cutoff */
    if (sp->min_p > 0.0f && cnt > 1) {
        float max_logit = val[0];
        float min_logit = max_logit + logf(sp->min_p);
        int lim = 1;
        while (lim < cnt && val[lim] >= min_logit) {
            lim++;
        }
        cnt = lim;
    }

    if (cnt == 1) {
        lfm_sampler_accept(sp, id[0]);
        return id[0];
    }

    /* 6. Temperature scaling & categorical sampling */
    float mx = val[0] / sp->temperature;
    float sum = 0.0f;
    float pr[1024];
    for (int i = 0; i < cnt; i++) {
        pr[i] = expf((val[i] / sp->temperature) - mx);
        sum += pr[i];
    }
    sp->rng ^= sp->rng >> 12; sp->rng ^= sp->rng << 25; sp->rng ^= sp->rng >> 27;
    float r = (float)((sp->rng * 0x2545F4914F6CDD1Dull) >> 40) / 16777216.0f * sum;
    float a2 = 0.0f;
    int chosen = id[cnt - 1];
    for (int i = 0; i < cnt; i++) {
        a2 += pr[i];
        if (r < a2) {
            chosen = id[i];
            break;
        }
    }
    lfm_sampler_accept(sp, chosen);
    return chosen;
}
