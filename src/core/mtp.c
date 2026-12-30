#include "mtp.h"
#include "model_spec.h"
#include "ops_simd.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int mtp_want_kv_eb(const xellm_engine *e) {
    return (e && e->kv_f16) ? 2 : 4;
}

int xellm_mtp_reserve_kv(xellm_session *s, int need) {
    const xellm_model *m = s->engine->model;
    const xellm_mtp *mtp = &m->mtp;
    if (!xellm_mtp_is_nextn(m)) return 0;
    const int eb = (s->kv_eb == 2 || s->kv_eb == 4) ? s->kv_eb : mtp_want_kv_eb(s->engine);
    const int need_idx = (mtp->kind == XELLM_MTP_QWEN4EXP_NEXTN && m->cfg.indexer_kpool > 0);
    if (need <= s->mtp_cap && s->mtp_kc && s->mtp_vc && eb == s->mtp_kv_eb &&
        (!need_idx || (s->mtp_idx_k_raw && s->mtp_idx_k_pool)))
        return 0;
    int ncap = s->mtp_cap ? s->mtp_cap : 256;
    while (ncap < need) ncap = ncap < s->ctx / 2 ? ncap * 2 : s->ctx;
    if (ncap > s->ctx) ncap = s->ctx;
    const size_t kvd = (size_t)mtp->kv_head[0] * (size_t)mtp->head_dim[0];
    const size_t new_sz = (size_t)ncap * kvd * (size_t)eb;
    if (s->engine->gpu) {
        int nk_gpu = 0, nv_gpu = 0;
        void *nk = xellm_gpu_alloc_host(new_sz, 4096, &nk_gpu);
        void *nv = xellm_gpu_alloc_host(new_sz, 4096, &nv_gpu);
        if (!nk || !nv) {
            xellm_gpu_free_host(nk, nk_gpu);
            xellm_gpu_free_host(nv, nv_gpu);
            return -1;
        }
        if (s->mtp_kc && s->mtp_cap > 0 && eb == s->mtp_kv_eb) {
            int copy_cnt = s->mtp_pos < ncap ? s->mtp_pos : ncap;
            if (copy_cnt > s->mtp_cap) copy_cnt = s->mtp_cap;
            memcpy(nk, s->mtp_kc, (size_t)copy_cnt * kvd * (size_t)eb);
            memcpy(nv, s->mtp_vc, (size_t)copy_cnt * kvd * (size_t)eb);
        }
        xellm_gpu_free_host(s->mtp_kc, s->mtp_kc_is_gpu);
        xellm_gpu_free_host(s->mtp_vc, s->mtp_vc_is_gpu);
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
    s->mtp_kv_eb = eb;
    return 0;
}

int xellm_mtp_ensure_h_buf(xellm_session *s, int need) {
    if (need <= s->mtp_h_cap && s->mtp_h_buf) return 0;
    const int H = xellm_mtp_h_dim(s->engine->model);
    int ncap = s->mtp_h_cap ? s->mtp_h_cap : (s->engine->max_batch + 32);
    while (ncap < need) ncap *= 2;
    float *nb = realloc(s->mtp_h_buf, (size_t)ncap * (size_t)H * sizeof(float));
    if (!nb) return -1;
    s->mtp_h_buf = nb;
    s->mtp_h_cap = ncap;
    return 0;
}

int xellm_mtp_ensure_pend_buf(xellm_session *s, int need) {
    if (need <= s->mtp_pend_cap) return 0;
    int ncap = need < 16 ? 16 : need;
    const int H = xellm_mtp_h_dim(s->engine->model);
    int32_t *nt = realloc(s->mtp_pend_toks, (size_t)ncap * sizeof(int32_t));
    if (!nt) return -1;
    s->mtp_pend_toks = nt;
    float *nh = realloc(s->mtp_pend_h, (size_t)ncap * (size_t)H * sizeof(float));
    if (!nh) return -1;
    s->mtp_pend_h = nh;
    s->mtp_pend_cap = ncap;
    return 0;
}

int xellm_mtp_run_nextn(xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                      int pos0, float *logits, float *h_next_out) {
    const xellm_model_spec *spec = xellm_model_spec_for(s->engine->model);
    return spec->mtp_run ? spec->mtp_run(s, tok, h_prev, n, pos0, logits, h_next_out) : -1;
}

void xellm_mtp_flush_pending(xellm_session *s) {
    if (!s || s->mtp_pend_n <= 0) return;
    if (s->mtp_on && s->engine && xellm_mtp_is_nextn(s->engine->model)) {
        xellm_mtp_run_nextn(s, s->mtp_pend_toks, s->mtp_pend_h, s->mtp_pend_n, s->mtp_pos, NULL, NULL);
        s->mtp_pos += s->mtp_pend_n;
    }
    s->mtp_pend_n = 0;
}

static void mtp_init_inv_freq(double *dst, int head_dim, int rd, float base, const float *rope_freqs) {
    for (int j = 0; j < head_dim / 2; j++) {
        float rf = rope_freqs ? rope_freqs[j] : 1.0f;
        if (!(rf > 0.0f)) rf = 1.0f;
        dst[j] = (j < rd / 2) ? (pow((double)base, -2.0 * j / rd) / (double)rf) : 0.0;
    }
}

void xellm_session_set_mtp(xellm_session *s, int enable) {
    if (!s || !s->engine || !s->engine->model) return;
    const xellm_model *m = s->engine->model;
    const xellm_mtp *mtp = &m->mtp;
    if (!enable || mtp->kind == XELLM_MTP_NONE) { s->mtp_on = 0; return; }
    if (s->amd) { s->mtp_on = 1; return; }      /* its draft layer always follows the text */
    const int H = xellm_mtp_h_dim(m);
    if (!s->mtp_pending_h) s->mtp_pending_h = calloc((size_t)H, sizeof(float));
    if (!s->mtp_pending_h || xellm_mtp_ensure_h_buf(s, s->engine->max_batch + 32)) return;

    s->mtp_trunk_swa_l = -1;
    s->mtp_trunk_glob_l = -1;
    if (xellm_mtp_is_nextn(m)) {
        mtp_init_inv_freq(s->mtp_inv_freq, mtp->head_dim[0], mtp->rope_dim[0], mtp->rope_base[0], NULL);
        if (xellm_mtp_reserve_kv(s, s->cap > 0 ? s->cap : 256)) return;
    } else if (mtp->kind == XELLM_MTP_GEMMA4_AST) {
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
                xellm_layer_kv_head(&m->cfg, l) == mtp->kv_head[swa_idx] &&
                xellm_layer_head_dim(&m->cfg, l) == mtp->head_dim[swa_idx]) {
                s->mtp_trunk_swa_l = l;
            }
            if (m->cfg.window[l] == 0 && s->mtp_trunk_glob_l < 0 && glob_idx >= 0 &&
                xellm_layer_kv_head(&m->cfg, l) == mtp->kv_head[glob_idx] &&
                xellm_layer_head_dim(&m->cfg, l) == mtp->head_dim[glob_idx]) {
                s->mtp_trunk_glob_l = l;
            }
        }
        if (s->mtp_trunk_swa_l < 0 || s->mtp_trunk_glob_l < 0) return;
    }
    s->mtp_draft0_tok = -1;
    s->mtp_draft0_pos = -1;
    s->mtp_on = 1;
}

int xellm_session_has_mtp(const xellm_session *s) {
    return s && s->mtp_on && s->engine && s->engine->model && s->engine->model->mtp.kind != XELLM_MTP_NONE;
}

int xellm_mtp_default_draft(const xellm_model *m) {
    if (!m || m->mtp.kind == XELLM_MTP_NONE) return 0;
    if (m->amd_only) return 2;
    const xellm_arch_profile *prof = xellm_arch_profile_for(m);
    if (m->had_block > 0 && m->mtp.kind == XELLM_MTP_QWEN35_NEXTN) return prof->mtp_default_draft;
    if (m->mtp.predict_layers > 0) return m->mtp.predict_layers;
    return prof->mtp_default_draft > 0 ? prof->mtp_default_draft : 1;
}

float xellm_mtp_auto_p_min(int max_mtp) {
    return max_mtp > 1 ? 0.5f : 0.0f;
}

static int xellm_mtp_draft_impl(xellm_session *s, int32_t last_tok, int max_draft, float p_min, int32_t *draft_out) {
    if (xellm_session_has_mtp(s) && s->amd && draft_out && s->pos < s->ctx)
        return last_tok >= 0 && last_tok < s->engine->model->cfg.n_vocab ? xellm_amd_draft(s->amd, last_tok, max_draft, p_min, draft_out) : 0;
    if (!xellm_session_has_mtp(s) || !s->mtp_has_pending || s->pos <= 0 || !draft_out || max_draft <= 0) return 0;
    const xellm_model *m = s->engine->model;
    const int V = m->cfg.n_vocab, H = xellm_mtp_h_dim(m);
    if (last_tok < 0 || last_tok >= V) return 0;
    if (!s->mtp_logits) {
        s->mtp_logits = malloc(sizeof(float) * (size_t)V);
        if (!s->mtp_logits) return 0;
    }
    if (xellm_mtp_ensure_h_buf(s, 2)) return 0;
    float *h_step_a = s->mtp_h_buf;
    float *h_step_b = s->mtp_h_buf + H;
    const int base_pos = s->pos;

    int cnt = 0;
    int32_t cur_tok = last_tok;
    const float *cur_h = s->mtp_pending_h;

    for (int k = 0; k < max_draft; k++) {
        float *next_h = (k + 1 < max_draft) ? ((k & 1) ? h_step_a : h_step_b) : NULL;
        int rc = 0;
        if (xellm_mtp_is_nextn(m)) {
            if (k == 0 && s->mtp_pend_n > 0) {
                int batch_n = s->mtp_pend_n + 1;
                if (s->mtp_pos + batch_n > s->ctx) {
                    xellm_mtp_flush_pending(s);
                    break;
                }
                if (xellm_mtp_ensure_pend_buf(s, batch_n) != 0) break;
                s->mtp_pend_toks[s->mtp_pend_n] = cur_tok;
                memcpy(s->mtp_pend_h + (size_t)s->mtp_pend_n * H, cur_h, sizeof(float) * (size_t)H);
                int step_pos = s->mtp_pos;
                rc = xellm_mtp_run_nextn(s, s->mtp_pend_toks, s->mtp_pend_h, batch_n, step_pos, s->mtp_logits, next_h);
                s->mtp_pend_n = 0;
                if (rc != 0) break;
                s->mtp_draft0_tok = cur_tok;
                s->mtp_draft0_pos = step_pos + batch_n - 1;
                s->mtp_pos = step_pos + batch_n;
            } else {
                if (s->mtp_pos >= s->ctx) break;
                int step_pos = s->mtp_pos;
                rc = xellm_mtp_run_nextn(s, &cur_tok, cur_h, 1, step_pos, s->mtp_logits, next_h);
                if (rc != 0) break;
                if (k == 0) { s->mtp_draft0_tok = cur_tok; s->mtp_draft0_pos = step_pos; }
                s->mtp_pos = step_pos + 1;
            }
        } else {
            const xellm_model_spec *spec = xellm_model_spec_for(m);
            if (!spec || !spec->mtp_step) break;
            rc = spec->mtp_step(s, cur_tok, cur_h, base_pos, base_pos, s->mtp_logits, NULL);
            if (rc != 0) break;
        }

        double select_start = s->engine->prof_on ? xellm_prof_now() : 0;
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
                if (s->engine->prof_on) s->engine->mtp_prof.selection += xellm_prof_now() - select_start;
                break;
            }
        }
        if (s->engine->prof_on) s->engine->mtp_prof.selection += xellm_prof_now() - select_start;
        draft_out[cnt++] = best;
        const xellm_model_spec *spec = xellm_model_spec_for(m);
        if (spec && spec->mtp_post_proj && next_h != NULL) {
            spec->mtp_post_proj(s, next_h);
        }
        cur_tok = best;
        cur_h = next_h;
    }
    if (s->engine->prof_on) { s->engine->mtp_prof.drafts++; s->engine->mtp_prof.draft_tokens += cnt; }
    return cnt;
}

int xellm_mtp_draft(xellm_session *s, int32_t last_tok, int max_draft, float p_min, int32_t *draft_out) {
    xellm_engine *e = s ? s->engine : NULL;
    double start = e && e->prof_on ? xellm_prof_now() : 0;
    int rc = xellm_mtp_draft_impl(s, last_tok, max_draft, p_min, draft_out);
    if (e && e->prof_on) e->mtp_prof.draft_wall += xellm_prof_now() - start;
    return rc;
}

static void xellm_mtp_on_accept_impl(xellm_session *s, const int32_t *tokens, int n_accept) {
    if (!xellm_session_has_mtp(s) || !tokens || n_accept < 1 || s->mtp_h_n < n_accept) return;
    xellm_engine *e = s->engine;
    if (e->prof_on) { e->mtp_prof.accepts++; e->mtp_prof.accepted_tokens += n_accept - 1; }
    const xellm_model *m = e->model;
    const int H = xellm_mtp_h_dim(m);

    if (xellm_mtp_is_nextn(m)) {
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
            if (xellm_mtp_ensure_pend_buf(s, rem + 1)) return;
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

void xellm_mtp_on_accept(xellm_session *s, const int32_t *tokens, int n_accept) {
    xellm_engine *e = s ? s->engine : NULL;
    double start = e && e->prof_on ? xellm_prof_now() : 0;
    xellm_mtp_on_accept_impl(s, tokens, n_accept);
    if (e && e->prof_on) e->mtp_prof.accept_wall += xellm_prof_now() - start;
}
