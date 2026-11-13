#define _GNU_SOURCE
#include "engine_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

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
    else if (lfm_engine_gpu_active(e)) snprintf(e->kernel_desc, sizeof e->kernel_desc, "%s+xmx", e->kernel);
    else snprintf(e->kernel_desc, sizeof e->kernel_desc, "%s", e->kernel);
}

lfm_engine *lfm_engine_new(const lfm_model *m, int nthreads, int max_batch, int pin) {
    const lfm_config *c = &m->cfg;
    const int E = c->n_embd, HD = c->n_head * c->head_dim, FF = c->n_ff;
    int has_conv = 0;
    for (int l = 0; l < c->n_layer; l++) if (c->kind[l] == L_CONV || c->kind[l] == L_GDN) { has_conv = 1; break; }
    if (E > MAXK || HD > MAXK || FF > MAXK || c->ssm_d_inner > MAXK || c->head_dim > LFM_MAX_HEAD_DIM || c->head_dim % QK ||
        (has_conv && (c->conv_k < 2 || c->conv_k > 16)) || HD % QK)
        return NULL;
    if (max_batch < 1) max_batch = 1;
    if (nthreads <= 0) nthreads = pool_default_threads();
    if (nthreads < 1) nthreads = 1;
    lfm_engine *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->m = m; e->nt = nthreads; e->B = max_batch; e->kv_f16 = 1;
    e->gpu_mode = lfm_gpu_env_mode();
    e->gpu_min_n = lfm_gpu_min_n();
    if (m->repack_is_gpu && lfm_gpu_available()) e->gpu = lfm_gpu_new();
    e->dot = quant_pick_q4_kernel(&e->kernel);
    e->dot4 = quant_pick_q4_kernel4();
    e->dot2x4 = quant_pick_q4_kernel2x4();
    e->dot8 = quant_pick_q4_kernel8();
    e->dot16 = quant_pick_q4_kernel16();
    e->dot8x4 = quant_pick_q4_kernel8x4();
    e->gemm8 = quant_pick_q4_gemm8();
    e->gemm16 = quant_pick_q4_gemm16();
    e->maxk = imax(imax(E, HD), imax(FF, c->ssm_d_inner));
    e->maxout = imax(imax(3 * E, FF), imax(2 * HD, imax(c->n_kv_head * c->head_dim, c->ssm_conv_channels)));
    e->qstride = e->maxk / QK;
    if (e->gpu) {
        e->x  = lfm_gpu_alloc_host(sizeof(float) * (size_t)max_batch * E, 4096, &e->x_is_gpu);
        e->qa = lfm_gpu_alloc_host(sizeof(block_q8) * (size_t)max_batch * e->qstride, 4096, &e->qa_is_gpu);
        e->ha = lfm_gpu_alloc_host(sizeof(uint16_t) * (size_t)max_batch * e->maxk, 4096, &e->ha_is_gpu);
        e->hb = lfm_gpu_alloc_host(sizeof(uint16_t) * (size_t)max_batch * e->maxk, 4096, &e->hb_is_gpu);
        for (int i = 0; i < 4; i++)
            e->b[i] = lfm_gpu_alloc_host(sizeof(float) * (size_t)max_batch * e->maxout, 4096, &e->b_is_gpu[i]);
    } else {
        e->x  = xalloc(sizeof(float) * (size_t)max_batch * E);
        e->qa = xalloc(sizeof(block_q8) * (size_t)max_batch * e->qstride);
        for (int i = 0; i < 4; i++) e->b[i] = xalloc(sizeof(float) * (size_t)max_batch * e->maxout);
    }
    e->fa = xalloc(sizeof(float) * (size_t)max_batch * e->maxk);
    int max_h = max_batch > 16 ? max_batch : 16;
    e->hlast = xalloc(sizeof(float) * (size_t)max_h * E);
    size_t hq_row = (E % 256 == 0) ? (size_t)(E / 256) * sizeof(block_q8K) : 0;
    size_t hq_q8  = (size_t)(E / QK) * sizeof(block_q8);
    if (hq_q8 > hq_row) hq_row = hq_q8;
    e->hq = xalloc(hq_row * (size_t)max_h);
    e->tmp = xalloc(sizeof(float) * (size_t)nthreads * E);
    e->inv_freq = xalloc(sizeof(double) * (size_t)(c->head_dim / 2));
    e->inv_freq_swa = xalloc(sizeof(double) * (size_t)(c->head_dim / 2));
    if (e->gpu) {
        size_t if_sz = sizeof(float) * (size_t)(c->head_dim / 2);
        e->inv_freq_f32 = lfm_gpu_alloc_host(if_sz, 64, &e->inv_freq_is_gpu);
        e->inv_freq_swa_f32 = lfm_gpu_alloc_host(if_sz, 64, &e->inv_freq_is_gpu);
    }
    if (!e->x || !e->qa || !e->fa || !e->b[0] || !e->b[1] || !e->b[2] || !e->b[3] || !e->hlast || !e->hq || !e->tmp || !e->inv_freq || !e->inv_freq_swa) {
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
    e->pool = pool_create(nthreads, pin);
    if (!e->pool) { lfm_engine_free(e); return NULL; }
    return e;
}

void lfm_engine_free(lfm_engine *e) {
    if (!e) return;
    if (e->pool) pool_destroy(e->pool);
    lfm_gpu_free_host(e->x, e->x_is_gpu);
    lfm_gpu_free_host(e->qa, e->qa_is_gpu);
    if (e->ha) lfm_gpu_free_host(e->ha, e->ha_is_gpu);
    if (e->hb) lfm_gpu_free_host(e->hb, e->hb_is_gpu);
    for (int i = 0; i < 4; i++) lfm_gpu_free_host(e->b[i], e->b_is_gpu[i]);
    if (e->gpu) lfm_gpu_free(e->gpu);
    free(e->fa);
    lfm_gpu_free_host(e->inv_freq_f32, e->inv_freq_is_gpu);
    lfm_gpu_free_host(e->inv_freq_swa_f32, e->inv_freq_is_gpu);
    free(e->hlast); free(e->hq); free(e->tmp); free(e->inv_freq); free(e->inv_freq_swa); free(e);
}
int lfm_engine_gpu_active(const lfm_engine *e) {
    return e && !e->fp16 && e->gpu && e->gpu_mode > 0 && e->m->repack_is_gpu && e->qa_is_gpu &&
           e->b_is_gpu[0] && e->b_is_gpu[1] && e->b_is_gpu[2] && e->b_is_gpu[3];
}
const char *lfm_engine_kernel(const lfm_engine *e) { return e ? e->kernel_desc : ""; }
int lfm_engine_threads(const lfm_engine *e) { return e->nt; }
void lfm_engine_set_fp16(lfm_engine *e, int fp16) {
    if (!e) return;
    e->fp16 = fp16 != 0;
    refresh_kernel_desc(e);
}
void lfm_engine_set_gpu(lfm_engine *e, int mode) {
    if (!e) return;
    e->gpu_mode = mode < 0 ? lfm_gpu_env_mode() : mode;
    refresh_kernel_desc(e);
}
void lfm_engine_set_kv_f16(lfm_engine *e, int kv_f16) {
    if (!e) return;
    if (kv_f16 < 0) { e->kv_f16 = 1; e->kv_f16_set = 0; }
    else { e->kv_f16 = kv_f16 != 0; e->kv_f16_set = 1; }
}
void lfm_engine_set_profile(lfm_engine *e, int enable) { if (e) e->prof_on = enable != 0; }
void lfm_engine_reset_profile(lfm_engine *e) { if (e) memset(e->prof, 0, sizeof e->prof); }
void lfm_engine_print_profile(const lfm_engine *e, FILE *out) {
    if (!e || !out) return;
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
}

/* ---------- sessions ---------- */
static size_t conv_state_bytes(const lfm_session *s) {
    const lfm_config *c = &s->e->m->cfg;
    if (s->n_conv <= 0 || c->conv_k <= 1) return 0;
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
static int engine_want_kv_eb(const lfm_engine *e) {
    int f16 = e->kv_f16 && (!e->fp16 || e->kv_f16_set);
    return f16 ? 2 : 4;
}

static int session_reserve(lfm_session *s, int need) {
    const int want_eb = engine_want_kv_eb(s->e);
    const int eb_changed = (s->pos == 0 && s->kv_eb != want_eb);
    if (need <= s->cap && !eb_changed) return 0;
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
            size_t new_sz = (size_t)acap * kvd * (size_t)eb;
            if (s->e->gpu) {
                int nk_gpu = 0, nv_gpu = 0;
                void *nk = lfm_gpu_alloc_host(new_sz, 4096, &nk_gpu);
                void *nv = lfm_gpu_alloc_host(new_sz, 4096, &nv_gpu);
                if (!nk || !nv) {
                    lfm_gpu_free_host(nk, nk_gpu);
                    lfm_gpu_free_host(nv, nv_gpu);
                    return -1;
                }
                if (s->kc[a] && s->cap_a[a] > 0 && eb == s->kv_eb) {
                    int copy_cnt = s->pos < acap ? s->pos : acap;
                    if (s->win_a[a] > 0 && copy_cnt > s->cap_a[a]) copy_cnt = s->cap_a[a];
                    memcpy(nk, s->kc[a], (size_t)copy_cnt * kvd * (size_t)eb);
                    memcpy(nv, s->vc[a], (size_t)copy_cnt * kvd * (size_t)eb);
                }
                lfm_gpu_free_host(s->kc[a], s->kc_is_gpu ? s->kc_is_gpu[a] : 0);
                lfm_gpu_free_host(s->vc[a], s->vc_is_gpu ? s->vc_is_gpu[a] : 0);
                s->kc[a] = nk; s->vc[a] = nv;
                if (s->kc_is_gpu) s->kc_is_gpu[a] = nk_gpu;
                if (s->vc_is_gpu) s->vc_is_gpu[a] = nv_gpu;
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
        }
    }
    int mch = (ncap + LFM_KV_CHUNK - 1) / LFM_KV_CHUNK;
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
    s->cap = ncap;
    s->kv_eb = eb;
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
    for (int a = 0; s->kc && s->vc && a < s->n_attn; a++) {
        lfm_gpu_free_host(s->kc[a], s->kc_is_gpu ? s->kc_is_gpu[a] : 0);
        lfm_gpu_free_host(s->vc[a], s->vc_is_gpu ? s->vc_is_gpu[a] : 0);
    }
    free(s->kc); free(s->vc); free(s->kc_is_gpu); free(s->vc_is_gpu);
    free(s->cap_a); free(s->win_a); free(s->kvd_a);
    lfm_gpu_free_host(s->conv, s->conv_is_gpu);
    lfm_gpu_free_host(s->gdn_conv, s->gdn_is_gpu);
    lfm_gpu_free_host(s->gdn, s->gdn_is_gpu);
    free(s->conv_idx); free(s->gdn_idx); free(s->attn_idx); free(s->attn_part); free(s->ph);
    free(s);
}
void lfm_session_reset(lfm_session *s) {
    size_t cbytes = conv_state_bytes(s), gc = gdn_conv_bytes(s), gm = gdn_mat_bytes(s);
    s->pos = 0; s->ph[0] = FNV_BASIS;
    if (s->conv && cbytes > 0) memset(s->conv, 0, cbytes);
    if (s->gdn_conv && gc > 0) memset(s->gdn_conv, 0, gc);
    if (s->gdn && gm > 0)      memset(s->gdn, 0, gm);
}
int lfm_session_pos(const lfm_session *s) { return s->pos; }
int lfm_session_ctx(const lfm_session *s) { return s->ctx; }
int lfm_session_batch(const lfm_session *s) { return s && s->e ? s->e->B : 128; }
size_t lfm_session_state_bytes(const lfm_session *s) {
    size_t kv_bytes = 0;
    for (int a = 0; a < s->n_attn; a++) kv_bytes += 2 * (size_t)s->cap_a[a] * s->kvd_a[a] * (size_t)s->kv_eb;
    return conv_state_bytes(s) + gdn_conv_bytes(s) + gdn_mat_bytes(s) + kv_bytes;
}

/* ---------- forward ---------- */
static void run_chunk(fw_t *f, const int32_t *tok, const float *embd, float *logits) {
    lfm_engine *e = f->e; const lfm_config *c = f->c;
    const int gpu_chunk = lfm_engine_gpu_active(e) && (e->gpu_mode == 2 || f->n >= e->gpu_min_n);
    const int gpu_pipe = lfm_engine_gpu_active(e) && e->gpu_mode >= 3 && f->n >= e->gpu_min_n && !e->fp16 &&
                         c->head_dim >= 128 && c->head_dim <= LFM_MAX_HEAD_DIM;
    pool_set_spin(e->pool, !gpu_chunk);
    const int E = c->n_embd, FF = c->n_ff;
    float *b0 = e->b[0], *b1 = e->b[1], *b2 = e->b[2], *b3 = e->b[3];
    const int pr = e->prof_on, pm = f->n > 1 ? 1 : 0;
    double pt = pr ? prof_now() : 0.0;
#define PT(fld) do { if (pr) { double _n = prof_now(); e->prof[pm].fld += _n - pt; pt = _n; } } while (0)
    if (pr) { e->prof[pm].calls++; e->prof[pm].toks += f->n; }
    if (embd) memcpy(e->x, embd, (size_t)f->n * E * sizeof(float));
    else      ops_embed(f, tok);
    PT(embed);
    const int gpu_sys_f16 = lfm_engine_gpu_active(e) && e->gpu_mode >= 1 && f->m->fp16_b_buf &&
                            f->n >= e->gpu_min_n && f->n >= 32 && !e->fp16 &&
                            c->head_dim >= 128 && c->head_dim <= LFM_MAX_HEAD_DIM && (E % 64) == 0 && (FF % 64) == 0;
    if (gpu_sys_f16) {
        const char *gdn_gpu_env = getenv("LFMX_GDN_GPU");
        const int gdn_on_gpu = (gdn_gpu_env && *gdn_gpu_env == '1');
        lfm_gpu_rmsnorm_f16(e->gpu, e->x, E, f->m->layer[0].attn_norm, e->ha, E, f->n, E, c->eps);

        for (int l = 0; l < c->n_layer; l++) {
            const lfm_layer *L = &f->m->layer[l];
            f->L = L; f->layer = l;
            float *res;
            if (c->kind[l] == L_CONV) {
                mm_task t1[] = { { &L->in_proj, b0, 3 * E } };
                lfm_gpu_mm_f16_async(e->gpu, t1, 1, e->ha, E, f->n);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                float *st = f->s->conv + (size_t)f->s->conv_idx[l] * (c->conv_k - 1) * E;
                lfm_gpu_short_conv(e->gpu, b0, 3 * E, e->ha, E, st, L->conv, f->n, E, c->conv_k);
                if (pr) { lfm_gpu_sync(e->gpu); PT(conv); }
                mm_task t2[] = { { &L->out_proj, b2, E } };
                lfm_gpu_mm_f16_async(e->gpu, t2, 1, e->ha, E, f->n);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                res = b2;
            } else if (c->kind[l] == L_GDN) {
                const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
                const int Hk = c->ssm_n_group, Hv = c->ssm_dt_rank, S = c->ssm_d_state;
                float *dec = b3, *bet = b3 + (size_t)f->n * Hv;
                lfm_gpu_gdn_prep_alpha_beta(e->gpu, e->ha, E, L->ssm_alpha, L->ssm_beta,
                                            L->ssm_dt, L->ssm_a, dec, bet, f->n, E, Hv);
                mm_task t1[] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
                lfm_gpu_mm_f16_async(e->gpu, t1, 2, e->ha, E, f->n);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_conv); }
                const int gi = f->s->gdn_idx[l];
                float *g_conv = f->s->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
                float *g_st   = f->s->gdn + (size_t)gi * Hv * S * S;
                lfm_gpu_gdn_conv_silu(e->gpu, b0, CC, g_conv, L->conv_t, f->n, CC, c->conv_k);
                lfm_gpu_gdn_l2_norm_qk(e->gpu, b0, CC, f->n, Hk, S, c->eps, 1.0f / sqrtf((float)S));
                if (gdn_on_gpu) {
                    lfm_gpu_gdn_recurrence(e->gpu, b0, CC, b0 + Hk * S, CC, b0 + 2 * Hk * S, CC,
                                           dec, bet, g_st, b2, DI, f->n, Hk, Hv, S);
                } else {
                    lfm_gpu_sync(e->gpu);
                    ops_gdn_step(f, b0, dec, bet, g_st, b2);
                }
                if (pr) { if (gdn_on_gpu) lfm_gpu_sync(e->gpu); PT(conv); }
                lfm_gpu_gdn_norm_gate(e->gpu, b2, DI, b1, DI, L->ssm_norm, e->ha, DI, NULL, 0, f->n, Hv, S, c->eps);
                mm_task t2[] = { { &L->out_proj, b0, E } };
                lfm_gpu_mm_f16_async(e->gpu, t2, 1, e->ha, DI, f->n);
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
                lfm_gpu_mm_f16_async(e->gpu, t1, nt1, e->ha, E, f->n);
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
                lfm_gpu_mm_f16_async(e->gpu, t2, 1, e->ha, hd_l, f->n);
                if (pr) { lfm_gpu_sync(e->gpu); PT(mm_attn); }
                res = b0;
            }
            const float *post_op_w = L->ffn_norm ? L->post_attn_norm : NULL;
            const float *ffn_in_w  = L->ffn_norm ? L->ffn_norm : L->post_attn_norm;
            lfm_gpu_fused_add_rmsnorm_f16(e->gpu, e->x, E, res, E, post_op_w, ffn_in_w, e->ha, E, f->n, E, c->eps);
            if (pr) { lfm_gpu_sync(e->gpu); PT(postnorm); }

            lfm_gpu_gemm_gate_up_act_f16_async(e->gpu, e->ha, E, L->ffn_gate.fp16_b, L->ffn_up.fp16_b, e->hb, FF, f->n, E, FF, c->ffn_act);
            if (pr) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }
            mm_task t4[] = { { &L->ffn_down, b2, E } };
            lfm_gpu_mm_f16_async(e->gpu, t4, 1, e->hb, FF, f->n);
            if (pr) { lfm_gpu_sync(e->gpu); PT(silu_q); }

            const float *next_w = l + 1 < c->n_layer ? f->m->layer[l + 1].attn_norm : f->m->out_norm;
            const float out_scale = L->out_scale ? *L->out_scale : 1.0f;
            lfm_gpu_fused_add_rmsnorm_scale_f16(e->gpu, e->x, E, b2, E, L->post_ffn_norm, next_w, e->ha, E, f->n, E, c->eps, out_scale);
            if (pr) { lfm_gpu_sync(e->gpu); PT(postnorm); }
        }
        lfm_gpu_sync(e->gpu);
        PT(mm_ffn);
        if (logits) { ops_head(f, logits); PT(head); }
        return;
    }
    for (int l = 0; l < c->n_layer; l++) {
        const lfm_layer *L = &f->m->layer[l];
        f->L = L; f->layer = l;
        const float *post_op_w = L->ffn_norm ? L->post_attn_norm : NULL;
        const float *ffn_in_w  = L->ffn_norm ? L->ffn_norm : L->post_attn_norm;
        ops_norm_quant(f, e->x, E, L->attn_norm); PT(norm_q);
        if (c->kind[l] == L_CONV) {
            mm_task t1[] = { { &L->in_proj, b0, 3 * E } };
            ops_mm(f, t1, 1); PT(mm_conv);
            ops_conv(f, b0, b1); PT(conv);
            ops_quant(f, b1, E, E); PT(norm_q);
            mm_task t2[] = { { &L->out_proj, b2, E } };
            ops_mm(f, t2, 1); PT(mm_conv);
            ops_postnorm_res(f, b2, E, post_op_w); PT(postnorm);
        } else if (c->kind[l] == L_GDN) {
            const int CC = c->ssm_conv_channels, DI = c->ssm_d_inner;
            const int Hv = c->ssm_dt_rank, S = c->ssm_d_state;
            mm_task t1[] = { { &L->in_proj, b0, CC }, { &L->gate, b1, DI } };
            ops_mm(f, t1, 2); PT(mm_conv);
            float *dec = b3, *bet = b3 + (size_t)f->n * Hv;
            const int gi = f->s->gdn_idx[l];
            float *g_conv = f->s->gdn_conv + (size_t)gi * (c->conv_k - 1) * CC;
            float *g_st   = f->s->gdn + (size_t)gi * Hv * S * S;
            ops_gdn_prep_alpha_beta(f, dec, bet);
            ops_gdn_conv_silu_qk(f, b0, g_conv);
            ops_gdn_step(f, b0, dec, bet, g_st, b2); PT(conv);
            ops_gdn_norm_gate(f, b2, b1, b0);
            ops_quant(f, b0, DI, DI); PT(norm_q);
            mm_task t2[] = { { &L->out_proj, b2, E } };
            ops_mm(f, t2, 1); PT(mm_conv);
            ops_postnorm_res(f, b2, E, post_op_w); PT(postnorm);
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
            if (c->q_gate[l]) {
                ops_split_q_gate(f, b0, b3, hd_l);
                q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
            }
            if (gpu_pipe) {
                int a = f->s->attn_idx[l];
                const float *ifreq = c->window[l] ? e->inv_freq_swa_f32 : e->inv_freq_f32;
                const int r_dim = c->window[l] ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : d_l)
                                               : (c->rope_dim > 0 ? c->rope_dim : d_l);
                lfm_gpu_attn_qk_prep_rope(e->gpu, q_ptr, hd_l, b1, kvd_l, v_in, kvd_l, L->q_norm, L->k_norm,
                                          ifreq, f->s->kc[a], f->s->vc[a],
                                          f->pos0, c->window[l], f->s->cap_a[a],
                                          f->n, c->n_head, kv_l, d_l, c->eps, c->v_norm, r_dim);
                PT(qk_prep);
                float sc = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)d_l);
                lfm_gpu_attn_flash(e->gpu, q_ptr, hd_l, f->s->kc[a], f->s->vc[a], g_in, ld_gate,
                                   b2, hd_l, NULL, f->pos0, c->window[l], f->s->cap_a[a], sc,
                                   f->n, c->n_head, kv_l, d_l);
                if (c->window[l]) PT(attn_swa); else PT(attn_glob);
            } else {
                PT(mm_attn);
                ops_qk_prep(f, q_ptr, b1, v_in); PT(qk_prep);
                ops_attention_ex(f, q_ptr, g_in, ld_gate, b2);
                if (c->window[l]) PT(attn_swa); else PT(attn_glob);
            }
            ops_quant(f, b2, hd_l, hd_l); PT(norm_q);
            mm_task t2[] = { { &L->o, b0, E } };
            ops_mm(f, t2, 1); PT(mm_attn);
            ops_postnorm_res(f, b0, E, post_op_w); PT(postnorm);
        }
        ops_norm_quant(f, e->x, E, ffn_in_w); PT(norm_q);
        mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
        ops_mm(f, t3, 2); PT(mm_ffn);
        ops_act_mul_quant(f, b0, b1, FF, c->ffn_act); PT(silu_q);
        mm_task t4[] = { { &L->ffn_down, b2, E } };
        ops_mm(f, t4, 1); PT(mm_ffn);
        const float out_scale = L->out_scale ? *L->out_scale : 1.0f;
        ops_postnorm_res_scale(f, b2, E, L->post_ffn_norm, out_scale); PT(postnorm);
    }
    if (gpu_pipe) { lfm_gpu_sync(e->gpu); PT(mm_ffn); }
    if (logits) { ops_head(f, logits); PT(head); }
#undef PT
}

int lfm_forward(lfm_session *s, const int32_t *tokens, int n, float *logits) {
    lfm_engine *e = s->e; const lfm_model *m = e->m; const lfm_config *c = &m->cfg;
    if (n < 1 || !tokens) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return -1;
    if (n > s->ctx - s->pos) return -2;
    if (session_reserve(s, s->pos + n)) return -2;
    for (int off = 0; off < n; off += e->B) {
        int cn = n - off < e->B ? n - off : e->B;
        fw_t f = { 0 };
        f.e = e; f.s = s; f.m = m; f.c = c; f.n = cn; f.pos0 = s->pos;
        run_chunk(&f, tokens + off, NULL, (off + cn == n) ? logits : NULL);
        for (int i = 0; i < cn; i++)
            s->ph[s->pos + i + 1] = (s->ph[s->pos + i] ^ (uint64_t)(tokens[off + i] + 1)) * FNV_PRIME;
        s->pos += cn;
    }
    return 0;
}

int lfm_forward_embd(lfm_session *s, const float *embd, int n, float *logits) {
    if (!s || !embd || n < 1) return -1;
    lfm_engine *e = s->e; const lfm_model *m = e->m; const lfm_config *c = &m->cfg;
    if (n > s->ctx - s->pos) return -2;
    if (session_reserve(s, s->pos + n)) return -2;
    const int E = c->n_embd;
    for (int off = 0; off < n; off += e->B) {
        int cn = n - off < e->B ? n - off : e->B;
        fw_t f = { 0 };
        f.e = e; f.s = s; f.m = m; f.c = c; f.n = cn; f.pos0 = s->pos;
        run_chunk(&f, NULL, embd + (size_t)off * E, (off + cn == n) ? logits : NULL);
        for (int i = 0; i < cn; i++) {
            const uint32_t *bits = (const uint32_t *)(embd + (size_t)(off + i) * E);
            uint64_t h = s->ph[s->pos + i];
            for (int k = 0; k < E; k += 8) h = (h ^ (uint64_t)bits[k]) * FNV_PRIME;
            s->ph[s->pos + i + 1] = h;
        }
        s->pos += cn;
    }
    return 0;
}

int lfm_forward_spec(lfm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps) {
    lfm_engine *e = s->e; const lfm_model *m = e->m; const lfm_config *c = &m->cfg;
    if (n < 1 || !tokens) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return -1;
    if (n > s->ctx - s->pos) return -2;
    if (session_reserve(s, s->pos + n)) return -2;
    const size_t conv_floats = (size_t)s->n_conv * (c->conv_k - 1) * c->n_embd;
    for (int off = 0; off < n; off += e->B) {
        int cn = n - off < e->B ? n - off : e->B;
        fw_t f = { 0 };
        f.e = e; f.s = s; f.m = m; f.c = c; f.n = cn; f.pos0 = s->pos;
        f.all_logits = (logits != NULL);
        f.conv_snaps = conv_snaps ? conv_snaps + (size_t)off * conv_floats : NULL;
        f.conv_bytes = conv_floats * sizeof(float);
        run_chunk(&f, tokens + off, NULL, logits ? logits + (size_t)off * c->n_vocab : NULL);
        for (int i = 0; i < cn; i++)
            s->ph[s->pos + i + 1] = (s->ph[s->pos + i] ^ (uint64_t)(tokens[off + i] + 1)) * FNV_PRIME;
        s->pos += cn;
    }
    return 0;
}

void lfm_session_rollback(lfm_session *s, int target_pos, const float *saved_conv) {
    if (!s || target_pos < 0 || target_pos > s->pos) return;
    const lfm_config *c = &s->e->m->cfg;
    const size_t conv_bytes = (size_t)s->n_conv * (c->conv_k - 1) * c->n_embd * sizeof(float);
    if (saved_conv) {
        memcpy(s->conv, saved_conv, conv_bytes);
    }
    s->pos = target_pos;
}

size_t lfm_session_conv_bytes(const lfm_session *s) {
    if (!s || !s->e || !s->e->m) return 0;
    const lfm_config *c = &s->e->m->cfg;
    return (size_t)s->n_conv * (c->conv_k - 1) * c->n_embd * sizeof(float);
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

/* ---------- checkpoints ---------- */
lfm_ckpt *lfm_ckpt_save(const lfm_session *s) {
    const size_t conv_bytes = conv_state_bytes(s);
    const size_t gc_bytes = gdn_conv_bytes(s), gm_bytes = gdn_mat_bytes(s), gdn_bytes = gc_bytes + gm_bytes;
    size_t swa_bytes = 0;
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0 && s->cap_a[a] < s->ctx) {
            int cnt = s->pos < s->win_a[a] ? s->pos : s->win_a[a];
            swa_bytes += 2 * (size_t)cnt * s->kvd_a[a] * (size_t)s->kv_eb;
        }
    }
    lfm_ckpt *k = malloc(sizeof *k + conv_bytes + gdn_bytes + swa_bytes);
    if (!k) return NULL;
    k->pos = s->pos; k->kv_eb = s->kv_eb; k->hash = s->ph[s->pos];
    k->conv_bytes = conv_bytes; k->gdn_bytes = gdn_bytes; k->swa_bytes = swa_bytes;
    if (conv_bytes > 0 && s->conv) memcpy(k->data, s->conv, conv_bytes);
    uint8_t *dst = k->data + conv_bytes;
    if (gc_bytes > 0 && s->gdn_conv) { memcpy(dst, s->gdn_conv, gc_bytes); dst += gc_bytes; }
    if (gm_bytes > 0 && s->gdn)      { memcpy(dst, s->gdn,      gm_bytes); dst += gm_bytes; }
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
    return k;
}
int lfm_ckpt_restore(lfm_session *s, const lfm_ckpt *k) {
    const size_t conv_bytes = conv_state_bytes(s);
    const size_t gc_bytes = gdn_conv_bytes(s), gm_bytes = gdn_mat_bytes(s), gdn_bytes = gc_bytes + gm_bytes;
    if (!k || k->conv_bytes != conv_bytes || k->gdn_bytes != gdn_bytes || k->kv_eb != s->kv_eb ||
        k->pos > s->pos || s->ph[k->pos] != k->hash)
        return -1;
    if (conv_bytes > 0 && s->conv) memcpy(s->conv, k->data, conv_bytes);
    const uint8_t *src = k->data + conv_bytes;
    if (gc_bytes > 0 && s->gdn_conv) { memcpy(s->gdn_conv, src, gc_bytes); src += gc_bytes; }
    if (gm_bytes > 0 && s->gdn)      { memcpy(s->gdn,      src, gm_bytes); src += gm_bytes; }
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
    s->pos = k->pos;
    return 0;
}
int lfm_ckpt_pos(const lfm_ckpt *k) { return k->pos; }
size_t lfm_ckpt_bytes(const lfm_ckpt *k) { return sizeof *k + k->conv_bytes + k->gdn_bytes + k->swa_bytes; }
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
        for (int i = 1; i < V; i++) {
            if (lg[i] > lg[b]) b = i;
        }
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
