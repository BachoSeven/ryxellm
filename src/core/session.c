#include "engine_int.h"
#include "mtp_nextn.h"
#include "ops_simd.h"
#include "dspark.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

size_t lfm_conv_state_bytes(const lfm_session *s) {
    const lfm_config *c = &s->engine->model->cfg;
    if (c->conv_k <= 1) return 0;
    if (c->arch == ARCH_INKLING2 || c->arch == ARCH_INKLING2_LOOP)
        return (size_t)c->n_layer * (size_t)(c->conv_k - 1) * (size_t)lfm_ink_sconv_stride(c) * sizeof(float);
    if (s->n_conv <= 0) return 0;
    return (size_t)s->n_conv * (size_t)(c->conv_k - 1) * (size_t)c->n_embd * sizeof(float);
}
size_t lfm_gdn_conv_bytes(const lfm_session *s) {
    const lfm_config *c = &s->engine->model->cfg;
    if (s->n_gdn <= 0 || c->conv_k <= 1) return 0;
    return (size_t)s->n_gdn * (size_t)(c->conv_k - 1) * (size_t)c->ssm_conv_channels * sizeof(float);
}
size_t lfm_gdn_mat_bytes(const lfm_session *s) {
    const lfm_config *c = &s->engine->model->cfg;
    if (s->n_gdn <= 0) return 0;
    return (size_t)s->n_gdn * (size_t)c->ssm_dt_rank * (size_t)c->ssm_d_state * (size_t)c->ssm_d_state * sizeof(float);
}
size_t lfm_ple_conv_bytes(const lfm_session *s) {
    const lfm_config *c = &s->engine->model->cfg;
    if (c->arch != ARCH_QWEN4EXP || c->ple_layer < 0 || c->ple_conv_k <= 1) return 0;
    size_t hist = (size_t)(c->ple_conv_k - 1) * (size_t)c->ple_ngram_size;
    return hist * (size_t)c->hc_count * (size_t)c->n_embd * sizeof(float);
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

static int realloc_idx_buf(const lfm_engine *e, float **buf, int *is_gpu, size_t old_sz, size_t new_sz) {
    if (e->gpu) {
        int ng = 0;
        float *nb = lfm_gpu_alloc_host(new_sz, 64, &ng);
        if (!nb) return -1;
        if (*buf && old_sz > 0) memcpy(nb, *buf, old_sz < new_sz ? old_sz : new_sz);
        lfm_gpu_free_host(*buf, is_gpu ? *is_gpu : 0);
        *buf = nb;
        if (is_gpu) *is_gpu = ng;
        return 0;
    }
    float *nb = realloc(*buf, new_sz);
    if (!nb) return -1;
    *buf = nb;
    return 0;
}

size_t lfm_session_kv_row_bytes(const lfm_session *s, int attn_idx, lfm_kv_fmt fmt) {
    if (!s || attn_idx < 0 || attn_idx >= s->n_attn) return 0;
    const lfm_config *c = &s->engine->model->cfg;
    if (fmt == LFM_KV_FMT_TQ4) {
        int layer = -1;
        for (int l = 0; l < c->n_layer; l++) {
            if (c->kind[l] == L_ATTN && s->attn_idx[l] == attn_idx) { layer = l; break; }
        }
        int kv_h = layer >= 0 ? lfm_layer_kv_head(c, layer) : c->n_kv_head;
        int d    = layer >= 0 ? lfm_layer_head_dim(c, layer) : c->head_dim;
        return (size_t)kv_h * LFM_TQ4_HEAD_BYTES(d);
    }
    size_t eb = (fmt == LFM_KV_FMT_F16) ? 2u : 4u;
    return s->kvd_a[attn_idx] * eb;
}

int lfm_session_reserve(lfm_session *s, int need) {
    const lfm_kv_fmt want_fmt = lfm_engine_want_kv_fmt(s->engine);
    const int want_eb = lfm_engine_want_kv_eb(s->engine);
    const int eb_changed = (s->pos == 0 && (s->kv_eb != want_eb || s->kv_fmt != want_fmt));
    int swa_grow = 0;
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0) {
            int ring = s->win_a[a] + s->engine->max_batch;
            if (ring > s->ctx) ring = s->ctx;
            if (ring > s->cap_a[a]) { swa_grow = 1; break; }
        }
    }
    if (need <= s->cap && !eb_changed && !swa_grow) return 0;
    const lfm_config *c = &s->engine->model->cfg;
    int ncap = s->cap ? s->cap : 256;
    while (ncap < need) ncap = ncap < s->ctx / 2 ? ncap * 2 : s->ctx;
    if (ncap > s->ctx) ncap = s->ctx;

    const int eb = eb_changed ? want_eb : (s->kv_eb ? s->kv_eb : want_eb);
    const lfm_kv_fmt fmt = eb_changed ? want_fmt : (s->kv_eb ? s->kv_fmt : want_fmt);
    for (int a = 0; a < s->n_attn; a++) {
        int acap = ncap;
        if (s->win_a[a] > 0) {
            int ring = s->win_a[a] + s->engine->max_batch;
            if (ring > s->ctx) ring = s->ctx;
            acap = ring;
        }
        if (acap != s->cap_a[a] || eb != s->kv_eb || fmt != s->kv_fmt || !s->k_cache[a] || !s->v_cache[a]) {
            const size_t row_bytes = lfm_session_kv_row_bytes(s, a, fmt);
            size_t new_sz = (size_t)acap * row_bytes;
            const int old_cap_a = s->cap_a[a];
            if (s->engine->gpu) {
                int nk_gpu = 0, nv_gpu = 0;
                void *nk = lfm_gpu_alloc_host(new_sz, 4096, &nk_gpu);
                void *nv = lfm_gpu_alloc_host(new_sz, 4096, &nv_gpu);
                if (!nk || !nv) {
                    lfm_gpu_free_host(nk, nk_gpu);
                    lfm_gpu_free_host(nv, nv_gpu);
                    return -1;
                }
                lfm_gpu_sync(s->engine->gpu);
                if (s->k_cache[a] && s->cap_a[a] > 0 && eb == s->kv_eb && fmt == s->kv_fmt) {
                    copy_kv_preserve(nk, acap, s->k_cache[a], s->cap_a[a], s->pos, s->win_a[a], row_bytes);
                    copy_kv_preserve(nv, acap, s->v_cache[a], s->cap_a[a], s->pos, s->win_a[a], row_bytes);
                }
                lfm_gpu_free_host(s->k_cache[a], s->kc_is_gpu ? s->kc_is_gpu[a] : 0);
                lfm_gpu_free_host(s->v_cache[a], s->vc_is_gpu ? s->vc_is_gpu[a] : 0);
                s->k_cache[a] = nk; s->v_cache[a] = nv;
                if (s->kc_is_gpu) s->kc_is_gpu[a] = nk_gpu;
                if (s->vc_is_gpu) s->vc_is_gpu[a] = nv_gpu;
                s->cap_a[a] = acap;
                s->kv_row_bytes_a[a] = row_bytes;
            } else if (s->win_a[a] > 0 && s->k_cache[a] && s->pos > s->cap_a[a] && eb == s->kv_eb && fmt == s->kv_fmt) {
                void *nk = malloc(new_sz), *nv = malloc(new_sz);
                if (!nk || !nv) { free(nk); free(nv); return -1; }
                copy_kv_preserve(nk, acap, s->k_cache[a], s->cap_a[a], s->pos, s->win_a[a], row_bytes);
                copy_kv_preserve(nv, acap, s->v_cache[a], s->cap_a[a], s->pos, s->win_a[a], row_bytes);
                free(s->k_cache[a]); free(s->v_cache[a]);
                s->k_cache[a] = nk; s->v_cache[a] = nv;
                s->cap_a[a] = acap;
                s->kv_row_bytes_a[a] = row_bytes;
            } else {
                void *nk = realloc(s->k_cache[a], new_sz);
                if (!nk) return -1;
                s->k_cache[a] = nk;
                void *nv = realloc(s->v_cache[a], new_sz);
                if (!nv) return -1;
                s->v_cache[a] = nv;
                s->cap_a[a] = acap;
                s->kv_row_bytes_a[a] = row_bytes;
            }
            if (c->arch == ARCH_QWEN4EXP && c->indexer_kpool > 0) {
                const size_t hd = (size_t)c->indexer_head_dim * sizeof(float);
                const size_t kr_sz = (size_t)acap * hd;
                const size_t kp_sz = (size_t)(acap / c->indexer_kpool + 1) * hd;
                const size_t old_kr = old_cap_a > 0 ? (size_t)old_cap_a * hd : 0;
                const size_t old_kp = old_cap_a > 0 ? (size_t)(old_cap_a / c->indexer_kpool + 1) * hd : 0;
                if (realloc_idx_buf(s->engine, &s->idx_k_raw[a], s->idx_k_raw_is_gpu ? &s->idx_k_raw_is_gpu[a] : NULL, old_kr, kr_sz) != 0 ||
                    realloc_idx_buf(s->engine, &s->idx_k_pool[a], s->idx_k_pool_is_gpu ? &s->idx_k_pool_is_gpu[a] : NULL, old_kp, kp_sz) != 0)
                    return -1;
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
    if (ncap > s->cap || !s->prefix_hash) {
        uint64_t *nph = realloc(s->prefix_hash, ((size_t)ncap + 1) * sizeof(uint64_t));
        if (!nph) return -1;
        s->prefix_hash = nph;
        if (s->cap == 0) s->prefix_hash[0] = FNV_BASIS;
    }
    if (c->arch == ARCH_QWEN4EXP && c->ple_layer >= 0 && (ncap > s->cap || !s->tok_hist)) {
        int32_t *nth = realloc(s->tok_hist, (size_t)ncap * sizeof(int32_t));
        if (!nth) return -1;
        s->tok_hist = nth;
    }
    s->cap = ncap;
    s->kv_eb = eb;
    s->kv_fmt = fmt;
    if (s->mtp_on && lfm_mtp_reserve_kv(s, ncap)) return -1;
    return 0;
}


lfm_session *lfm_session_new(lfm_engine *e, int ctx) {
    const lfm_config *c = &e->model->cfg;
    if (ctx == 0) ctx = c->n_ctx;
    if (ctx < 1 || ctx > (1 << 20)) return NULL;
    lfm_session *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->engine = e; s->ctx = ctx;
    s->conv_idx = calloc((size_t)c->n_layer, sizeof(int));
    s->gdn_idx  = calloc((size_t)c->n_layer, sizeof(int));
    s->attn_idx = calloc((size_t)c->n_layer, sizeof(int));
    for (int l = 0; l < c->n_layer; l++) {
        if (c->kind[l] == L_CONV) s->conv_idx[l] = s->n_conv++;
        else if (c->kind[l] == L_GDN) s->gdn_idx[l] = s->n_gdn++;
        else s->attn_idx[l] = s->n_attn++;
    }
    size_t cbytes = lfm_conv_state_bytes(s);
    if (cbytes > 0) {
        if (e->gpu) {
            s->conv = lfm_gpu_alloc_host(cbytes, 4096, &s->conv_is_gpu);
            if (s->conv) memset(s->conv, 0, cbytes);
        } else {
            s->conv = calloc(1, cbytes);
        }
    }
    size_t gc_bytes = lfm_gdn_conv_bytes(s), gm_bytes = lfm_gdn_mat_bytes(s);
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
    s->k_cache = calloc((size_t)s->n_attn, sizeof(void *));
    s->v_cache = calloc((size_t)s->n_attn, sizeof(void *));
    s->kc_is_gpu = calloc((size_t)s->n_attn, sizeof(int));
    s->vc_is_gpu = calloc((size_t)s->n_attn, sizeof(int));
    s->cap_a = calloc((size_t)s->n_attn, sizeof(int));
    s->win_a = calloc((size_t)s->n_attn, sizeof(int));
    s->kvd_a = calloc((size_t)s->n_attn, sizeof(size_t));
    s->kv_row_bytes_a = calloc((size_t)s->n_attn, sizeof(size_t));
    if (c->arch == ARCH_QWEN4EXP && c->indexer_kpool > 0) {
        s->idx_k_raw         = calloc((size_t)s->n_attn, sizeof(float *));
        s->idx_k_pool        = calloc((size_t)s->n_attn, sizeof(float *));
        s->idx_k_raw_is_gpu  = calloc((size_t)s->n_attn, sizeof(int));
        s->idx_k_pool_is_gpu = calloc((size_t)s->n_attn, sizeof(int));
    }
    size_t pc_bytes = lfm_ple_conv_bytes(s);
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
        !s->k_cache || !s->v_cache || !s->kc_is_gpu || !s->vc_is_gpu || !s->cap_a || !s->win_a || !s->kvd_a || !s->kv_row_bytes_a ||
        lfm_session_reserve(s, init_cap)) {
        lfm_session_free(s); return NULL;
    }
    return s;
}
void lfm_session_free(lfm_session *s) {
    if (!s) return;
    if (s->engine && s->engine->gdn_verify_owner == s) s->engine->gdn_verify_owner = NULL;
    for (int a = 0; s->k_cache && s->v_cache && a < s->n_attn; a++) {
        lfm_gpu_free_host(s->k_cache[a], s->kc_is_gpu ? s->kc_is_gpu[a] : 0);
        lfm_gpu_free_host(s->v_cache[a], s->vc_is_gpu ? s->vc_is_gpu[a] : 0);
        if (s->idx_k_raw)  lfm_gpu_free_host(s->idx_k_raw[a], s->idx_k_raw_is_gpu ? s->idx_k_raw_is_gpu[a] : 0);
        if (s->idx_k_pool) lfm_gpu_free_host(s->idx_k_pool[a], s->idx_k_pool_is_gpu ? s->idx_k_pool_is_gpu[a] : 0);
    }
    free(s->idx_k_raw); free(s->idx_k_pool);
    free(s->idx_k_raw_is_gpu); free(s->idx_k_pool_is_gpu);
    free(s->ple_conv); free(s->tok_hist);
    free(s->k_cache); free(s->v_cache); free(s->kc_is_gpu); free(s->vc_is_gpu);
    free(s->cap_a); free(s->win_a); free(s->kvd_a); free(s->kv_row_bytes_a);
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
    free(s->conv_idx); free(s->gdn_idx); free(s->attn_idx); free(s->attn_part); free(s->prefix_hash);
    free(s);
}
void lfm_session_reset(lfm_session *s) {
    size_t cbytes = lfm_conv_state_bytes(s), gc = lfm_gdn_conv_bytes(s), gm = lfm_gdn_mat_bytes(s);
    s->pos = 0; s->prefix_hash[0] = FNV_BASIS;
    s->image_width = s->image_height = s->image_start = 0;
    s->gdn_verify_pending = 0;
    if (s->engine && s->engine->gdn_verify_owner == s) s->engine->gdn_verify_owner = NULL;
    s->mtp_pos = 0; s->mtp_has_pending = 0; s->mtp_h_n = 0; s->mtp_pend_n = 0;
    s->mtp_draft0_tok = -1; s->mtp_draft0_pos = -1;
    lfm_dspark_state_reset(s->dspark);
    s->dspark_tap_pos0 = 0;
    s->dspark_tap_n = 0;
    if (s->conv && cbytes > 0) memset(s->conv, 0, cbytes);
    if (s->gdn_conv && gc > 0) memset(s->gdn_conv, 0, gc);
    if (s->gdn && gm > 0)      memset(s->gdn, 0, gm);
    size_t pc = lfm_ple_conv_bytes(s);
    if (s->ple_conv && pc > 0) memset(s->ple_conv, 0, pc);
}
int lfm_session_pos(const lfm_session *s) { return s->pos; }
int lfm_session_ctx(const lfm_session *s) { return s->ctx; }
int lfm_session_batch(const lfm_session *s) {
    if (!s || !s->engine) return 128;
    return s->engine->B_auto ? s->engine->B_cap : s->engine->max_batch;
}
lfm_kv_fmt lfm_session_kv_fmt(const lfm_session *s) {
    return s ? s->kv_fmt : LFM_KV_FMT_F16;
}
size_t lfm_session_state_bytes(const lfm_session *s) {
    size_t kv_bytes = 0;
    for (int a = 0; a < s->n_attn; a++) kv_bytes += 2 * (size_t)s->cap_a[a] * s->kv_row_bytes_a[a];
    if (s->mtp_kc && s->mtp_cap > 0 && s->engine && lfm_mtp_is_nextn(s->engine->model)) {
        size_t mkvd = (size_t)s->engine->model->mtp.kv_head[0] * (size_t)s->engine->model->mtp.head_dim[0];
        size_t meb = (s->kv_eb == 2 || s->kv_eb == 4) ? (size_t)s->kv_eb : 2u;
        kv_bytes += 2 * (size_t)s->mtp_cap * mkvd * meb;
    }
    return lfm_conv_state_bytes(s) + lfm_gdn_conv_bytes(s) + lfm_gdn_mat_bytes(s) + lfm_ple_conv_bytes(s) + kv_bytes;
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


int lfm_session_completed_layers(const lfm_session *s, int *n_layers_out) {
    if (!s || !s->engine || !s->engine->model) return 0;
    int nl = s->engine->model->cfg.n_layer;
    if (n_layers_out) *n_layers_out = nl;
    if (!s->engine->gpu) return 0;
    return lfm_gpu_completed_layers(s->engine->gpu, nl);
}


void lfm_gdn_verify_commit(lfm_session *s) {
    if (!s || !s->gdn_verify_pending) return;
    lfm_engine *e = s->engine;
    double commit_start = e && e->prof_on ? lfm_prof_now() : 0;
    if (e && e->gdn_verify && e->gdn_verify_owner == s) {
        float *tmp = s->gdn; s->gdn = e->gdn_verify; e->gdn_verify = tmp;
        int tg = s->gdn_is_gpu; s->gdn_is_gpu = e->gdn_verify_is_gpu; e->gdn_verify_is_gpu = tg;
        e->gdn_verify_owner = NULL;
    }
    s->gdn_verify_pending = 0;
    if (e && e->prof_on) e->mtp_prof.commit += lfm_prof_now() - commit_start;
}

int lfm_gdn_verify_ensure(lfm_session *s, int n) {
    if (!s || s->n_gdn <= 0) return 0;
    lfm_engine *e = s->engine;
    if (e->gdn_verify_owner && e->gdn_verify_owner != s && e->gdn_verify_owner->gdn_verify_pending)
        lfm_gdn_verify_commit(e->gdn_verify_owner);
    const size_t gm = lfm_gdn_mat_bytes(s);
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
        const lfm_config *c = &e->model->cfg;
        int ncap = n < 16 ? 16 : n;
        size_t per_tok = (size_t)c->ssm_conv_channels + 2 * (size_t)c->ssm_dt_rank;
        float *nl = realloc(e->gdn_log, (size_t)s->n_gdn * (size_t)ncap * per_tok * sizeof(float));
        if (!nl) return -1;
        e->gdn_log = nl;
        e->gdn_log_cap = ncap;
    }
    return 0;
}


static void lfm_session_rollback_impl(lfm_session *s, int target_pos, const float *saved_conv) {
    if (!s || target_pos < 0 || target_pos > s->pos) return;
    if (saved_conv) {
        const size_t cb = lfm_conv_state_bytes(s), gc = lfm_gdn_conv_bytes(s), pc = lfm_ple_conv_bytes(s);
        const char *src = (const char *)saved_conv;
        if (cb > 0 && s->conv)     { memcpy(s->conv, src, cb); src += cb; }
        if (gc > 0 && s->gdn_conv) { memcpy(s->gdn_conv, src, gc); src += gc; }
        if (pc > 0 && s->ple_conv) { memcpy(s->ple_conv, src, pc); }
    }
    if (s->gdn_verify_pending) {
        int keep = target_pos - s->gdn_verify_pos0;
        if (keep >= s->gdn_verify_n) {
            lfm_gdn_verify_commit(s);
        } else if (keep > 0 && s->engine && s->engine->gdn_log) {
            lfm_engine *e = s->engine;
            const lfm_model *m = e->model;
            const lfm_config *c = &m->cfg;
            const int C = c->ssm_conv_channels, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
            const int cap = e->gdn_log_cap;
            const size_t layer_stride = (size_t)cap * (size_t)(C + 2 * Hv);
            lfm_engine_ensure_batch(e, keep);
            lfm_fwd_ctx rf = { 0 };
            rf.engine = e; rf.session = s; rf.model = m; rf.cfg = c; rf.n_tok = keep;
            double replay_start = e->prof_on ? lfm_prof_now() : 0;
            for (int l = 0; l < c->n_layer; l++) {
                if (c->kind[l] != L_GDN) continue;
                rf.layer = l; rf.layer_w = &m->layer[l];
                const int gi = s->gdn_idx[l];
                const float *base = e->gdn_log + (size_t)gi * layer_stride;
                const float *lq = base;
                const float *ld = base + (size_t)cap * C;
                const float *lb = base + (size_t)cap * (C + Hv);
                float *g_st = s->gdn + (size_t)gi * Hv * S * S;
                ops_gdn_step(&rf, lq, ld, lb, g_st, e->scratch_b[2]);
            }
            if (e->prof_on) { e->mtp_prof.replay += lfm_prof_now() - replay_start; e->mtp_prof.replay_calls++; e->mtp_prof.replay_tokens += keep; }
            s->gdn_verify_pending = 0;
            if (e->gdn_verify_owner == s) e->gdn_verify_owner = NULL;
        } else {
            s->gdn_verify_pending = 0;
            if (s->engine && s->engine->gdn_verify_owner == s) s->engine->gdn_verify_owner = NULL;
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
    lfm_engine *e = s ? s->engine : NULL;
    double start = e && e->prof_on ? lfm_prof_now() : 0;
    lfm_session_rollback_impl(s, target_pos, saved_conv);
    if (e && e->prof_on) e->mtp_prof.rollback_wall += lfm_prof_now() - start;
}

size_t lfm_session_conv_bytes(const lfm_session *s) {
    if (!s || !s->engine || !s->engine->model) return 0;
    return lfm_conv_state_bytes(s) + lfm_gdn_conv_bytes(s) + lfm_ple_conv_bytes(s);
}


int lfm_session_attach_dspark(lfm_session *s, const lfm_dspark_model *dm) {
    if (!s || !s->engine || !s->engine->model) return -1;
    lfm_dspark_state_free(s->dspark);
    s->dspark = NULL;
    s->dspark_tap_pos0 = 0;
    s->dspark_tap_n = 0;
    if (!dm) return 0;
    const lfm_config *c = &s->engine->model->cfg;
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
    if (!s || !s->dspark || !s->dspark->model) return 0;
    int d = s->dspark->model->block_size - 1;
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
    const size_t conv_bytes = lfm_conv_state_bytes(s);
    const size_t gc_bytes = lfm_gdn_conv_bytes(s), gm_bytes = lfm_gdn_mat_bytes(s), gdn_bytes = gc_bytes + gm_bytes;
    const size_t pc_bytes = lfm_ple_conv_bytes(s);
    size_t swa_bytes = 0;
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0 && s->cap_a[a] < s->ctx) {
            int cnt = s->pos < s->win_a[a] ? s->pos : s->win_a[a];
            swa_bytes += 2 * (size_t)cnt * s->kv_row_bytes_a[a];
        }
    }
    const size_t mtp_h_bytes = (s->mtp_on && s->mtp_has_pending && s->mtp_pending_h)
                                   ? (size_t)lfm_mtp_h_dim(s->engine->model) * sizeof(float) : 0;
    lfm_ckpt *k = malloc(sizeof *k + conv_bytes + gdn_bytes + pc_bytes + swa_bytes + mtp_h_bytes);
    if (!k) return NULL;
    k->pos = s->pos; k->kv_eb = s->kv_eb; k->kv_fmt = s->kv_fmt; k->hash = s->prefix_hash[s->pos];
    k->image_start = s->image_start;
    k->image_width = s->image_width;
    k->image_height = s->image_height;
    k->conv_bytes = conv_bytes; k->gdn_bytes = gdn_bytes; k->swa_bytes = swa_bytes;
    k->ple_conv_bytes = pc_bytes;
    k->mtp_pos = s->mtp_pos; k->mtp_has_pending = s->mtp_has_pending; k->mtp_h_bytes = mtp_h_bytes;
    if (conv_bytes > 0 && s->conv) memcpy(k->data, s->conv, conv_bytes);
    uint8_t *dst = k->data + conv_bytes;
    if (gc_bytes > 0 && s->gdn_conv) { memcpy(dst, s->gdn_conv, gc_bytes); dst += gc_bytes; }
    const float *gdn_src = (s->gdn_verify_pending && s->engine && s->engine->gdn_verify) ? s->engine->gdn_verify : s->gdn;
    if (gm_bytes > 0 && gdn_src)      { memcpy(dst, gdn_src,      gm_bytes); dst += gm_bytes; }
    if (pc_bytes > 0 && s->ple_conv) { memcpy(dst, s->ple_conv, pc_bytes); dst += pc_bytes; }
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0 && s->cap_a[a] < s->ctx) {
            const size_t row_bytes = s->kv_row_bytes_a[a];
            int cnt = s->pos < s->win_a[a] ? s->pos : s->win_a[a];
            int q0 = s->pos - cnt, cap_a = s->cap_a[a];
            const uint8_t *kc = s->k_cache[a], *vc = s->v_cache[a];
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
    const size_t conv_bytes = lfm_conv_state_bytes(s);
    const size_t gc_bytes = lfm_gdn_conv_bytes(s), gm_bytes = lfm_gdn_mat_bytes(s), gdn_bytes = gc_bytes + gm_bytes;
    const size_t pc_bytes = lfm_ple_conv_bytes(s);
    if (!k || k->conv_bytes != conv_bytes || k->gdn_bytes != gdn_bytes ||
        k->ple_conv_bytes != pc_bytes || k->kv_eb != s->kv_eb || k->kv_fmt != s->kv_fmt ||
        k->pos > s->pos || s->prefix_hash[k->pos] != k->hash)
        return -1;
    s->gdn_verify_pending = 0;
    if (s->engine && s->engine->gdn_verify_owner == s) s->engine->gdn_verify_owner = NULL;
    s->mtp_pend_n = 0;
    if (conv_bytes > 0 && s->conv) memcpy(s->conv, k->data, conv_bytes);
    const uint8_t *src = k->data + conv_bytes;
    if (gc_bytes > 0 && s->gdn_conv) { memcpy(s->gdn_conv, src, gc_bytes); src += gc_bytes; }
    if (gm_bytes > 0 && s->gdn)      { memcpy(s->gdn,      src, gm_bytes); src += gm_bytes; }
    if (pc_bytes > 0 && s->ple_conv) { memcpy(s->ple_conv, src, pc_bytes); src += pc_bytes; }
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0 && s->cap_a[a] < s->ctx) {
            const size_t row_bytes = s->kv_row_bytes_a[a];
            int cnt = k->pos < s->win_a[a] ? k->pos : s->win_a[a];
            int q0 = k->pos - cnt, cap_a = s->cap_a[a];
            uint8_t *kc = s->k_cache[a], *vc = s->v_cache[a];
            for (int q = q0; q < k->pos; q++) {
                size_t off = (size_t)(q % cap_a) * row_bytes;
                memcpy(kc + off, src, row_bytes); src += row_bytes;
                memcpy(vc + off, src, row_bytes); src += row_bytes;
            }
        }
    }
    if (k->mtp_h_bytes > 0 && s->mtp_pending_h && k->mtp_h_bytes == (size_t)lfm_mtp_h_dim(s->engine->model) * sizeof(float)) {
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
    if (n < 0 || n > s->ctx || lfm_session_reserve(s, n)) return;
    uint64_t st = 0x9e3779b97f4a7c15ull ^ seed;
    for (int a = 0; a < s->n_attn; a++) {
        const size_t kvd = s->kvd_a[a];
        int slots = n < s->cap_a[a] ? n : s->cap_a[a];
        if (s->kv_fmt == LFM_KV_FMT_TQ4) {
            const lfm_config *c = &s->engine->model->cfg;
            int layer = -1;
            for (int l = 0; l < c->n_layer; l++) {
                if (c->kind[l] == L_ATTN && s->attn_idx[l] == a) { layer = l; break; }
            }
            int kv_h = layer >= 0 ? lfm_layer_kv_head(c, layer) : c->n_kv_head;
            int d    = layer >= 0 ? lfm_layer_head_dim(c, layer) : c->head_dim;
            size_t hb = LFM_TQ4_HEAD_BYTES(d);
            float tmp_vec[LFM_MAX_HEAD_DIM];
            for (int sl = 0; sl < slots; sl++) {
                for (int kvh = 0; kvh < kv_h; kvh++) {
                    for (int dd = 0; dd < d; dd++) tmp_vec[dd] = rnd(&st);
                    lfm_tq4_pack_head(tmp_vec, (uint8_t *)s->k_cache[a] + (size_t)sl * s->kv_row_bytes_a[a] + (size_t)kvh * hb, layer, kvh, d);
                    for (int dd = 0; dd < d; dd++) tmp_vec[dd] = rnd(&st);
                    lfm_tq4_pack_head(tmp_vec, (uint8_t *)s->v_cache[a] + (size_t)sl * s->kv_row_bytes_a[a] + (size_t)kvh * hb, layer, kvh, d);
                }
            }
        } else if (s->kv_eb == 2) {
            uint16_t *kc = s->k_cache[a], *vc = s->v_cache[a];
            for (size_t i = 0; i < (size_t)slots * kvd; i++) {
                kc[i] = lf_f32_to_f16(rnd(&st));
                vc[i] = lf_f32_to_f16(rnd(&st));
            }
        } else {
            float *kc = s->k_cache[a], *vc = s->v_cache[a];
            for (size_t i = 0; i < (size_t)slots * kvd; i++) {
                kc[i] = rnd(&st);
                vc[i] = rnd(&st);
            }
        }
    }
    size_t cf = lfm_conv_state_bytes(s) / sizeof(float);
    for (size_t i = 0; i < cf; i++) s->conv[i] = rnd(&st) * 0.1f;
    size_t gcf = lfm_gdn_conv_bytes(s) / sizeof(float);
    for (size_t i = 0; i < gcf; i++) s->gdn_conv[i] = rnd(&st) * 0.1f;
    size_t gmf = lfm_gdn_mat_bytes(s) / sizeof(float);
    for (size_t i = 0; i < gmf; i++) s->gdn[i] = rnd(&st) * 0.01f;
    for (int i = 0; i < n; i++) s->prefix_hash[i + 1] = (s->prefix_hash[i] ^ (uint64_t)(i + 1 + seed)) * FNV_PRIME;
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
