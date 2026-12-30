#include "engine_int.h"
#include "model_spec.h"

#include <stdlib.h>
#include <string.h>
#include <strings.h>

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

void xellm_engine_refresh_kernel_desc(xellm_engine *e) {
    if (!e) return;
    if (e->amd) snprintf(e->kernel_desc, sizeof e->kernel_desc, "amd igpu");
    else if (e->fp16) snprintf(e->kernel_desc, sizeof e->kernel_desc, "fp16");
    else if (xellm_engine_gpu_active(e)) snprintf(e->kernel_desc, sizeof e->kernel_desc, "%s+xmx%s",
                                                e->kernel, e->act_f32 ? "-f32a" : (e->act_f16 ? "-f16a" : ""));
    else snprintf(e->kernel_desc, sizeof e->kernel_desc, "%s", e->kernel);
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
    e->fp16 = fp16 != 0;
    xellm_engine_refresh_kernel_desc(e);
}
static void set_activation_f16(xellm_engine *e, int enable) {
    e->act_f16 = enable < 0 ? default_act_f16_for_model(e->model) : enable != 0;
}

static void set_activation_f32(xellm_engine *e, int enable) {
    const char *env = enable < 0 ? getenv("XELLM_ACT_F32") : NULL;
    e->act_f32 = enable < 0 ? env && *env == '1' : enable != 0;
}

void xellm_engine_set_act_f16(xellm_engine *e, int act_f16) {
    if (!e) return;
    set_activation_f16(e, act_f16);
    xellm_engine_refresh_kernel_desc(e);
}

void xellm_engine_set_act_f32(xellm_engine *e, int act_f32) {
    if (!e) return;
    set_activation_f32(e, act_f32);
    xellm_engine_refresh_kernel_desc(e);
}

uint32_t xellm_engine_kv_cache_flags(const xellm_engine *e) {
    if (!e) return 0u;
    uint32_t flags = 0u;
    if (e->fp16)    flags |= (1u << 0);
    if (e->act_f16) flags |= (1u << 1);
    if (e->act_f32) flags |= (1u << 2);
    return flags;
}
static void set_gpu_mode(xellm_engine *e, int mode) {
    e->gpu_mode = mode < 0 ? xellm_gpu_env_mode() : mode;
}

void xellm_engine_set_gpu(xellm_engine *e, int mode) {
    if (!e) return;
    set_gpu_mode(e, mode);
    xellm_engine_refresh_kernel_desc(e);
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
    e->kv_f16 = kv_f16 != 0;
    e->kv_f16_set = kv_f16 >= 0;
}
void xellm_engine_set_kv_tq4(xellm_engine *e, int kv_tq4) {
    if (e) e->kv_tq4 = kv_tq4 > 0;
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

int xellm_engine_config_threads(const xellm_engine_cfg *cfg) {
    int nthreads = cfg->nthreads;
    if (cfg->cpu_list && cfg->cpu_list[0]) {
        int list_n = pool_parse_cpu_list(cfg->cpu_list, NULL, 0);
        if (list_n <= 0) return -1;
        if (nthreads <= 0) nthreads = list_n;
    } else if (nthreads <= 0) {
        nthreads = pool_default_threads();
    }
    return nthreads < 1 ? 1 : nthreads;
}

void xellm_engine_apply_config(xellm_engine *e, const xellm_engine_cfg *cfg) {
    const xellm_model *m = e->model;
    const char *mtp_fused_env = getenv("XELLM_MTP_FUSED_FFN");
    e->mtp_fused_ffn = !mtp_fused_env || strcmp(mtp_fused_env, "0") != 0;
    e->fp16 = cfg->fp16 != 0;
    set_activation_f16(e, cfg->act_f16);
    set_activation_f32(e, cfg->act_f32);
    xellm_engine_set_kv_f16(e, cfg->kv_f16);
    xellm_engine_set_kv_tq4(e, cfg->kv_tq4);
    set_gpu_mode(e, cfg->gpu_mode);
    xellm_engine_set_gpu_min_n(e, cfg->gpu_min_n);
    xellm_engine_set_gpu_head(e, cfg->gpu_head);
    xellm_engine_set_gpu_tg(e, cfg->gpu_tg);
    xellm_engine_set_profile(e, cfg->profile);

    const char *gpu_f16_env = getenv("XELLM_GPU_F16");
    int is_q4_0_model = (m->cfg.n_layer > 0);
    for (int l = 0; l < m->cfg.n_layer && is_q4_0_model; l++) {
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
