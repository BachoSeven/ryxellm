#include "qwen4/qwen4.h"
#include "ops_simd.h"
#include "kv_tq4.h"
#include "arena.h"
#include <stdlib.h>
#include <string.h>

#define QSA_GQA_MAX 8
#define QSA_CHUNK   256

static void q4_rope_vec(float *x, int dim, int r_dim, int pos, const double *ifreq) {
    const int r2 = r_dim / 2;
    for (int j = 0; j < r2; j++) {
        double ang = (double)pos * ifreq[j];
        float cs = (float)cos(ang), sn = (float)sin(ang);
        float x0 = x[j], x1 = x[j + r2];
        x[j]      = x0 * cs - x1 * sn;
        x[j + r2] = x0 * sn + x1 * cs;
    }
    (void)dim;
}

void ops_q4_qsa_update_kpool(xellm_fwd_ctx *f, int a, const float *idx_k) {
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, KP = c->indexer_kpool, ID = c->indexer_head_dim;
    const int D = xellm_layer_head_dim(c, f->layer);
    const int r_dim = c->rope_dim > 0 ? c->rope_dim : D;
    const double *ifreq = f->ifreq_override ? f->ifreq_override : f->engine->inv_freq;
    float *k_raw_cache  = f->idx_k_raw_override  ? f->idx_k_raw_override  : (a >= 0 && f->session->idx_k_raw  ? f->session->idx_k_raw[a]  : NULL);
    float *k_pool_cache = f->idx_k_pool_override ? f->idx_k_pool_override : (a >= 0 && f->session->idx_k_pool ? f->session->idx_k_pool[a] : NULL);
    if (!k_raw_cache || !k_pool_cache || KP <= 0) return;

    const float inv_kp = 1.0f / (float)KP;
    for (int t = 0; t < n; t++) {
        const int p = f->pos0 + t;
        memcpy(k_raw_cache + (size_t)p * ID, idx_k + (size_t)t * ID, (size_t)ID * sizeof(float));
        if ((p + 1) % KP == 0) {
            const int b = p / KP;
            float *dst = k_pool_cache + (size_t)b * ID;
            memset(dst, 0, (size_t)ID * sizeof(float));
            for (int m = 0; m < KP; m++) {
                const float *kr = k_raw_cache + (size_t)(b * KP + m) * ID;
                for (int i = 0; i < ID; i++) dst[i] += kr[i];
            }
            for (int i = 0; i < ID; i++) dst[i] *= inv_kp;
            rmsnorm(dst, L->index_k_norm, dst, ID, c->eps);
            q4_rope_vec(dst, ID, r_dim, b * KP, ifreq);
        }
    }
}

typedef struct {
    const xellm_fwd_ctx *fwd;
    const float *query;
    const float *gate;
    float *out;
    float *idx_q;
    const float *k_pool_cache;
    const void *k_cache;
    const void *v_cache;
    const double *ifreq;
    int *sel_all;
    int *n_sel_arr;
    float *scores_all;
    int *pids_all;
    float *q_had;      /* Optional pre-transformed Q in Hadamard domain for TQ4 (n == 1) */
    float *part;       /* Flash-Decoding partial buffer for n == 1: [n_chunks][H][D + 2] */
    int n_chunks;
    size_t max_sel_per_tok;
    int max_full_p;
    int n_top_pool;
    int r_dim;
    int kv_elem_bytes;
    float scale;
    float idx_scale;
} qsa_sparse_job;

static int qsa_cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* Min-heap comparison: returns 1 if pool a is strictly worse than pool b
 * (lower score, or equal score with larger pool id). */
static inline int qsa_pool_worse(const float *scores, int a, int b) {
    return scores[a] < scores[b] || (scores[a] == scores[b] && a > b);
}

static void qsa_heap_sift_down(int *heap, int heap_sz, int i, const float *scores) {
    int val = heap[i];
    for (;;) {
        int left = i * 2 + 1;
        if (left >= heap_sz) break;
        int worst = left;
        int right = left + 1;
        if (right < heap_sz && qsa_pool_worse(scores, heap[right], heap[left]))
            worst = right;
        if (!qsa_pool_worse(scores, heap[worst], val)) break;
        heap[i] = heap[worst];
        i = worst;
    }
    heap[i] = val;
}

static void qsa_select_top_pools(const float *scores, int n_full_p, int take_p, int *pool_ids) {
    if (take_p <= 0) return;
    if (take_p >= n_full_p) {
        for (int b = 0; b < n_full_p; b++) pool_ids[b] = b;
        return;
    }
    for (int i = 0; i < take_p; i++) pool_ids[i] = i;
    for (int i = (take_p >> 1) - 1; i >= 0; i--)
        qsa_heap_sift_down(pool_ids, take_p, i, scores);
    float root_sc = scores[pool_ids[0]];
    int root_id = pool_ids[0];
    for (int b = take_p; b < n_full_p; b++) {
        float sb = scores[b];
        if (sb > root_sc || (sb == root_sc && b < root_id)) {
            pool_ids[0] = b;
            qsa_heap_sift_down(pool_ids, take_p, 0, scores);
            root_id = pool_ids[0];
            root_sc = scores[root_id];
        }
    }
    /* Sort selected pool ids ascending for sequential KV cache access. */
    qsort(pool_ids, (size_t)take_p, sizeof(int), qsa_cmp_int);
}

static void qsa_score_pools_range(const qsa_sparse_job *j, const float *iq_t, int lo, int hi, float *scores) {
    const xellm_config *c = j->fwd->cfg;
    const int ID = c->indexer_head_dim, IH = c->indexer_n_head;
    const float idx_scale = j->idx_scale;
    for (int b = lo; b < hi; b++) {
        const float *kp_v = j->k_pool_cache + (size_t)b * ID;
        float sc = 0.0f;
        for (int h = 0; h < IH; h++) {
            const float *qh = iq_t + (size_t)h * ID;
            float d = 0.0f;
            int i = 0;
#if defined(__AVX2__)
            __m256 vd = _mm256_setzero_ps();
            for (; i + 8 <= ID; i += 8)
                vd = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kp_v + i), vd);
            d = hsum256_ps(vd);
#endif
            for (; i < ID; i++) d += qh[i] * kp_v[i];
            if (d > 0.0f) sc += d;
        }
        scores[b] = sc * idx_scale;
    }
}

typedef struct {
    const qsa_sparse_job *j;
    const float *iq_t;
    float *scores;
    int n_full_p;
} qsa_score_ctx;

static void qsa_score_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qsa_score_ctx *sc = ctx;
    int lo, hi;
    while (pool_next(sc->j->fwd->engine->pool, sc->n_full_p, 64, &lo, &hi))
        qsa_score_pools_range(sc->j, sc->iq_t, lo, hi, sc->scores);
}

static void qsa_select_tok(const qsa_sparse_job *j, int t, int *sel_pos, int *n_sel_out,
                           float *scores, int *pool_ids, int allow_mt_score) {
    const xellm_fwd_ctx *f = j->fwd;
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int KP = c->indexer_kpool, ID = c->indexer_head_dim, IH = c->indexer_n_head;
    const int p = f->pos0 + t;
    const int n_full_p = (p + 1) / KP;
    const int tail_start = n_full_p * KP;
    int n_sel = 0;

    if (p + 1 <= c->indexer_top_k) {
        for (int kp = 0; kp <= p; kp++) sel_pos[n_sel++] = kp;
        *n_sel_out = n_sel;
        return;
    }

    float *iq_t = j->idx_q + (size_t)t * IH * ID;
    for (int h = 0; h < IH; h++) {
        rmsnorm(iq_t + (size_t)h * ID, L->index_q_norm, iq_t + (size_t)h * ID, ID, c->eps);
        q4_rope_vec(iq_t + (size_t)h * ID, ID, j->r_dim, p, j->ifreq);
    }

    if (allow_mt_score && pool_size(f->engine->pool) > 1 && n_full_p >= 256) {
        qsa_score_ctx sc = { j, iq_t, scores, n_full_p };
        pool_run(f->engine->pool, qsa_score_job, &sc);
    } else {
        qsa_score_pools_range(j, iq_t, 0, n_full_p, scores);
    }

    int take_p = j->n_top_pool < n_full_p ? j->n_top_pool : n_full_p;
    qsa_select_top_pools(scores, n_full_p, take_p, pool_ids);
    for (int k = 0; k < take_p; k++) {
        int b_id = pool_ids[k];
        for (int m = 0; m < KP; m++) sel_pos[n_sel++] = b_id * KP + m;
    }
    for (int kp = tail_start; kp <= p; kp++) sel_pos[n_sel++] = kp;
    *n_sel_out = n_sel;
}

static inline float qsa_exp_fast1(float x) {
#if defined(__AVX2__)
    return _mm256_cvtss_f32(exp256_ps(_mm256_set1_ps(x)));
#else
    return expf(x);
#endif
}

/* Compute attention over sel_pos[kp_lo..kp_hi-1] for nh (1..QSA_GQA_MAX) query heads
 * sharing KV head kvh. For TQ4 (kv_elem_bytes == 1), q_ptrs[r] must already be in the
 * Hadamard domain, and acc_out[r] is returned in the Hadamard domain. */
static void qsa_mha_chunk_gqa(const qsa_sparse_job *j, int kvh, int nh,
                              const float *const q_ptrs[QSA_GQA_MAX],
                              const int *sel_pos, int kp_lo, int kp_hi,
                              float m_out[QSA_GQA_MAX], float l_out[QSA_GQA_MAX],
                              float acc_out[QSA_GQA_MAX][XELLM_MAX_HEAD_DIM]) {
    const xellm_config *c = j->fwd->cfg;
    const int KV = xellm_layer_kv_head(c, j->fwd->layer);
    const int D = xellm_layer_head_dim(c, j->fwd->layer);
    const size_t kvd = (size_t)KV * D;
    const int eb = j->kv_elem_bytes;
    const int vl = kp_hi - kp_lo;
    const float scale = j->scale;

    /* 1. Q @ K^T: load/unpack each K vector once across all nh GQA query heads. */
    _Alignas(32) float sc[QSA_GQA_MAX][QSA_CHUNK];
    if (eb == 1) {
        const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
        float kf_buf[XELLM_MAX_HEAD_DIM];
        for (int ci = 0; ci < vl; ci++) {
            const int kp = sel_pos[kp_lo + ci];
            const uint8_t *k_ptr = (const uint8_t *)j->k_cache + ((size_t)kp * KV + kvh) * hb;
            xellm_tq4_unpack_had(k_ptr, kf_buf, D);
#if defined(__AVX2__)
            __m256 s[QSA_GQA_MAX];
            for (int r = 0; r < nh; r++) s[r] = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 vk = _mm256_loadu_ps(kf_buf + d);
                for (int r = 0; r < nh; r++)
                    s[r] = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptrs[r] + d), vk, s[r]);
            }
            for (int r = 0; r < nh; r++) {
                float dot = hsum256_ps(s[r]);
                for (int dt = d; dt < D; dt++) dot += q_ptrs[r][dt] * kf_buf[dt];
                sc[r][ci] = dot * scale;
            }
#else
            for (int r = 0; r < nh; r++) {
                float dot = 0.0f;
                for (int d = 0; d < D; d++) dot += q_ptrs[r][d] * kf_buf[d];
                sc[r][ci] = dot * scale;
            }
#endif
        }
    } else if (eb == 2) {
        for (int ci = 0; ci < vl; ci++) {
            const int kp = sel_pos[kp_lo + ci];
            const uint16_t *k_ptr = (const uint16_t *)j->k_cache + (size_t)kp * kvd + (size_t)kvh * D;
#if defined(__F16C__) && defined(__AVX2__)
            __m256 s[QSA_GQA_MAX];
            for (int r = 0; r < nh; r++) s[r] = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k_ptr + d)));
                for (int r = 0; r < nh; r++)
                    s[r] = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptrs[r] + d), vk, s[r]);
            }
            for (int r = 0; r < nh; r++) {
                float dot = hsum256_ps(s[r]);
                for (int dt = d; dt < D; dt++) dot += q_ptrs[r][dt] * lf_f16_to_f32(k_ptr[dt]);
                sc[r][ci] = dot * scale;
            }
#else
            for (int r = 0; r < nh; r++) {
                float dot = 0.0f;
                for (int d = 0; d < D; d++) dot += q_ptrs[r][d] * lf_f16_to_f32(k_ptr[d]);
                sc[r][ci] = dot * scale;
            }
#endif
        }
    } else {
        for (int ci = 0; ci < vl; ci++) {
            const int kp = sel_pos[kp_lo + ci];
            const float *k_ptr = (const float *)j->k_cache + (size_t)kp * kvd + (size_t)kvh * D;
#if defined(__AVX2__)
            __m256 s[QSA_GQA_MAX];
            for (int r = 0; r < nh; r++) s[r] = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 vk = _mm256_loadu_ps(k_ptr + d);
                for (int r = 0; r < nh; r++)
                    s[r] = _mm256_fmadd_ps(_mm256_loadu_ps(q_ptrs[r] + d), vk, s[r]);
            }
            for (int r = 0; r < nh; r++) {
                float dot = hsum256_ps(s[r]);
                for (int dt = d; dt < D; dt++) dot += q_ptrs[r][dt] * k_ptr[dt];
                sc[r][ci] = dot * scale;
            }
#else
            for (int r = 0; r < nh; r++) {
                float dot = 0.0f;
                for (int d = 0; d < D; d++) dot += q_ptrs[r][d] * k_ptr[d];
                sc[r][ci] = dot * scale;
            }
#endif
        }
    }

    /* 2. Vectorized block softmax using exp256_ps. */
    for (int r = 0; r < nh; r++) {
        float *sr = sc[r];
#if defined(__AVX2__)
        __m256 vmax = _mm256_set1_ps(-INFINITY);
        int k = 0;
        for (; k + 8 <= vl; k += 8) vmax = _mm256_max_ps(vmax, _mm256_load_ps(sr + k));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float mx = _mm_cvtss_f32(m128);
        for (; k < vl; k++) if (sr[k] > mx) mx = sr[k];
        for (int pad = vl; pad < ((vl + 7) & ~7); pad++) sr[pad] = -INFINITY;
        __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
        for (k = 0; k < vl; k += 8) {
            __m256 p = exp256_ps(_mm256_sub_ps(_mm256_load_ps(sr + k), vmx));
            _mm256_store_ps(sr + k, p);
            vsum = _mm256_add_ps(vsum, p);
        }
        m_out[r] = mx;
        l_out[r] = hsum256_ps(vsum);
#else
        float mx = -INFINITY;
        for (int k = 0; k < vl; k++) if (sr[k] > mx) mx = sr[k];
        float sum = 0.0f;
        for (int k = 0; k < vl; k++) { sr[k] = expf(sr[k] - mx); sum += sr[k]; }
        m_out[r] = mx;
        l_out[r] = sum;
#endif
    }

    /* 3. P @ V: load/unpack each V vector once across all nh GQA query heads. */
    for (int r = 0; r < nh; r++) memset(acc_out[r], 0, (size_t)D * sizeof(float));

    if (eb == 1) {
        const size_t hb = XELLM_TQ4_HEAD_BYTES(D);
        float vf_buf[XELLM_MAX_HEAD_DIM];
        for (int ci = 0; ci < vl; ci++) {
            int any = 0;
            for (int r = 0; r < nh; r++) if (sc[r][ci] != 0.0f) { any = 1; break; }
            if (!any) continue;
            const int kp = sel_pos[kp_lo + ci];
            const uint8_t *v_ptr = (const uint8_t *)j->v_cache + ((size_t)kp * KV + kvh) * hb;
            xellm_tq4_unpack_had(v_ptr, vf_buf, D);
#if defined(__AVX2__)
            int d = 0;
            for (; d + 32 <= D; d += 32) {
                __m256 vv0 = _mm256_loadu_ps(vf_buf + d);
                __m256 vv1 = _mm256_loadu_ps(vf_buf + d + 8);
                __m256 vv2 = _mm256_loadu_ps(vf_buf + d + 16);
                __m256 vv3 = _mm256_loadu_ps(vf_buf + d + 24);
                for (int r = 0; r < nh; r++) {
                    float w = sc[r][ci];
                    if (w == 0.0f) continue;
                    __m256 vw = _mm256_set1_ps(w);
                    float *ao = acc_out[r] + d;
                    _mm256_storeu_ps(ao,      _mm256_fmadd_ps(vw, vv0, _mm256_loadu_ps(ao)));
                    _mm256_storeu_ps(ao + 8,  _mm256_fmadd_ps(vw, vv1, _mm256_loadu_ps(ao + 8)));
                    _mm256_storeu_ps(ao + 16, _mm256_fmadd_ps(vw, vv2, _mm256_loadu_ps(ao + 16)));
                    _mm256_storeu_ps(ao + 24, _mm256_fmadd_ps(vw, vv3, _mm256_loadu_ps(ao + 24)));
                }
            }
            for (; d + 8 <= D; d += 8) {
                __m256 vv = _mm256_loadu_ps(vf_buf + d);
                for (int r = 0; r < nh; r++) {
                    float w = sc[r][ci];
                    if (w == 0.0f) continue;
                    _mm256_storeu_ps(acc_out[r] + d,
                                     _mm256_fmadd_ps(_mm256_set1_ps(w), vv, _mm256_loadu_ps(acc_out[r] + d)));
                }
            }
            for (; d < D; d++) {
                float v = vf_buf[d];
                for (int r = 0; r < nh; r++) acc_out[r][d] += sc[r][ci] * v;
            }
#else
            for (int r = 0; r < nh; r++) {
                float w = sc[r][ci];
                if (w == 0.0f) continue;
                for (int d = 0; d < D; d++) acc_out[r][d] += w * vf_buf[d];
            }
#endif
        }
    } else if (eb == 2) {
        for (int ci = 0; ci < vl; ci++) {
            int any = 0;
            for (int r = 0; r < nh; r++) if (sc[r][ci] != 0.0f) { any = 1; break; }
            if (!any) continue;
            const int kp = sel_pos[kp_lo + ci];
            const uint16_t *v_ptr = (const uint16_t *)j->v_cache + (size_t)kp * kvd + (size_t)kvh * D;
#if defined(__F16C__) && defined(__AVX2__)
            int d = 0;
            for (; d + 32 <= D; d += 32) {
                __m256 vv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v_ptr + d)));
                __m256 vv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v_ptr + d + 8)));
                __m256 vv2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v_ptr + d + 16)));
                __m256 vv3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v_ptr + d + 24)));
                for (int r = 0; r < nh; r++) {
                    float w = sc[r][ci];
                    if (w == 0.0f) continue;
                    __m256 vw = _mm256_set1_ps(w);
                    float *ao = acc_out[r] + d;
                    _mm256_storeu_ps(ao,      _mm256_fmadd_ps(vw, vv0, _mm256_loadu_ps(ao)));
                    _mm256_storeu_ps(ao + 8,  _mm256_fmadd_ps(vw, vv1, _mm256_loadu_ps(ao + 8)));
                    _mm256_storeu_ps(ao + 16, _mm256_fmadd_ps(vw, vv2, _mm256_loadu_ps(ao + 16)));
                    _mm256_storeu_ps(ao + 24, _mm256_fmadd_ps(vw, vv3, _mm256_loadu_ps(ao + 24)));
                }
            }
            for (; d + 8 <= D; d += 8) {
                __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v_ptr + d)));
                for (int r = 0; r < nh; r++) {
                    float w = sc[r][ci];
                    if (w == 0.0f) continue;
                    _mm256_storeu_ps(acc_out[r] + d,
                                     _mm256_fmadd_ps(_mm256_set1_ps(w), vv, _mm256_loadu_ps(acc_out[r] + d)));
                }
            }
            for (; d < D; d++) {
                float v = lf_f16_to_f32(v_ptr[d]);
                for (int r = 0; r < nh; r++) acc_out[r][d] += sc[r][ci] * v;
            }
#else
            for (int r = 0; r < nh; r++) {
                float w = sc[r][ci];
                if (w == 0.0f) continue;
                for (int d = 0; d < D; d++) acc_out[r][d] += w * lf_f16_to_f32(v_ptr[d]);
            }
#endif
        }
    } else {
        for (int ci = 0; ci < vl; ci++) {
            int any = 0;
            for (int r = 0; r < nh; r++) if (sc[r][ci] != 0.0f) { any = 1; break; }
            if (!any) continue;
            const int kp = sel_pos[kp_lo + ci];
            const float *v_ptr = (const float *)j->v_cache + (size_t)kp * kvd + (size_t)kvh * D;
#if defined(__AVX2__)
            int d = 0;
            for (; d + 32 <= D; d += 32) {
                __m256 vv0 = _mm256_loadu_ps(v_ptr + d);
                __m256 vv1 = _mm256_loadu_ps(v_ptr + d + 8);
                __m256 vv2 = _mm256_loadu_ps(v_ptr + d + 16);
                __m256 vv3 = _mm256_loadu_ps(v_ptr + d + 24);
                for (int r = 0; r < nh; r++) {
                    float w = sc[r][ci];
                    if (w == 0.0f) continue;
                    __m256 vw = _mm256_set1_ps(w);
                    float *ao = acc_out[r] + d;
                    _mm256_storeu_ps(ao,      _mm256_fmadd_ps(vw, vv0, _mm256_loadu_ps(ao)));
                    _mm256_storeu_ps(ao + 8,  _mm256_fmadd_ps(vw, vv1, _mm256_loadu_ps(ao + 8)));
                    _mm256_storeu_ps(ao + 16, _mm256_fmadd_ps(vw, vv2, _mm256_loadu_ps(ao + 16)));
                    _mm256_storeu_ps(ao + 24, _mm256_fmadd_ps(vw, vv3, _mm256_loadu_ps(ao + 24)));
                }
            }
            for (; d + 8 <= D; d += 8) {
                __m256 vv = _mm256_loadu_ps(v_ptr + d);
                for (int r = 0; r < nh; r++) {
                    float w = sc[r][ci];
                    if (w == 0.0f) continue;
                    _mm256_storeu_ps(acc_out[r] + d,
                                     _mm256_fmadd_ps(_mm256_set1_ps(w), vv, _mm256_loadu_ps(acc_out[r] + d)));
                }
            }
            for (; d < D; d++) {
                float v = v_ptr[d];
                for (int r = 0; r < nh; r++) acc_out[r][d] += sc[r][ci] * v;
            }
#else
            for (int r = 0; r < nh; r++) {
                float w = sc[r][ci];
                if (w == 0.0f) continue;
                for (int d = 0; d < D; d++) acc_out[r][d] += w * v_ptr[d];
            }
#endif
        }
    }
}

static inline void qsa_merge_gqa(int nh, int D, float *m_tot, float *l_tot,
                                 float acc_tot[][XELLM_MAX_HEAD_DIM],
                                 const float *m_c, const float *l_c,
                                 float acc_c[][XELLM_MAX_HEAD_DIM], int *init) {
    if (!*init) {
        *init = 1;
        for (int r = 0; r < nh; r++) {
            m_tot[r] = m_c[r];
            l_tot[r] = l_c[r];
            memcpy(acc_tot[r], acc_c[r], (size_t)D * sizeof(float));
        }
        return;
    }
    for (int r = 0; r < nh; r++) {
        float mo = m_tot[r], mc = m_c[r];
        float mn = mo > mc ? mo : mc;
        float sp = qsa_exp_fast1(mo - mn);
        float s_c = qsa_exp_fast1(mc - mn);
        m_tot[r] = mn;
        l_tot[r] = l_tot[r] * sp + l_c[r] * s_c;
        int d = 0;
#if defined(__AVX2__)
        __m256 vsp = _mm256_set1_ps(sp), vsc = _mm256_set1_ps(s_c);
        for (; d + 8 <= D; d += 8) {
            __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(acc_tot[r] + d), vsp);
            _mm256_storeu_ps(acc_tot[r] + d, _mm256_fmadd_ps(_mm256_loadu_ps(acc_c[r] + d), vsc, a0));
        }
#endif
        for (; d < D; d++) acc_tot[r][d] = fmaf(acc_c[r][d], s_c, acc_tot[r][d] * sp);
    }
}

static inline void qsa_finalize_head(const qsa_sparse_job *j, int t, int h, int kvh,
                                     float l_val, float *acc) {
    const xellm_config *c = j->fwd->cfg;
    const int H = c->n_head, D = xellm_layer_head_dim(c, j->fwd->layer);
    if (j->kv_elem_bytes == 1)
        xellm_tq4_untransform_o(acc, j->fwd->layer, kvh, D);
    const float *gp = j->gate + (size_t)t * (2 * H * D) + (size_t)(2 * h + 1) * D;
    float *op = j->out + ((size_t)t * H + h) * D;
    const float inv_l = l_val > 0.0f ? 1.0f / l_val : 0.0f;
    for (int d = 0; d < D; d++) op[d] = (acc[d] * inv_l) * q4_sigmoid(gp[d]);
}

/* Compute all chunks for a single (t, kvh) sequentially into out. */
static void qsa_mha_kv_head(const qsa_sparse_job *j, int t, int kvh,
                            const int *sel_pos, int n_sel) {
    const xellm_config *c = j->fwd->cfg;
    const int H = c->n_head, KV = xellm_layer_kv_head(c, j->fwd->layer);
    const int D = xellm_layer_head_dim(c, j->fwd->layer);
    const int gqa = H / KV;
    const int eb = j->kv_elem_bytes;

    for (int g0 = 0; g0 < gqa; g0 += QSA_GQA_MAX) {
        const int nh = gqa - g0 < QSA_GQA_MAX ? gqa - g0 : QSA_GQA_MAX;
        const int h0 = kvh * gqa + g0;
        const float *q_ptrs[QSA_GQA_MAX];
        float q_had[QSA_GQA_MAX][XELLM_MAX_HEAD_DIM];
        for (int r = 0; r < nh; r++) {
            const float *qp = j->query + ((size_t)t * H + h0 + r) * D;
            if (eb == 1) {
                memcpy(q_had[r], qp, (size_t)D * sizeof(float));
                xellm_tq4_transform_q(q_had[r], j->fwd->layer, kvh, D);
                q_ptrs[r] = q_had[r];
            } else {
                q_ptrs[r] = qp;
            }
        }

        float m_tot[QSA_GQA_MAX], l_tot[QSA_GQA_MAX];
        float acc_tot[QSA_GQA_MAX][XELLM_MAX_HEAD_DIM];
        float m_c[QSA_GQA_MAX], l_c[QSA_GQA_MAX];
        float acc_c[QSA_GQA_MAX][XELLM_MAX_HEAD_DIM];
        int init = 0;
        for (int kp_lo = 0; kp_lo < n_sel; kp_lo += QSA_CHUNK) {
            int kp_hi = kp_lo + QSA_CHUNK < n_sel ? kp_lo + QSA_CHUNK : n_sel;
            qsa_mha_chunk_gqa(j, kvh, nh, q_ptrs, sel_pos, kp_lo, kp_hi, m_c, l_c, acc_c);
            qsa_merge_gqa(nh, D, m_tot, l_tot, acc_tot, m_c, l_c, acc_c, &init);
        }
        for (int r = 0; r < nh; r++)
            qsa_finalize_head(j, t, h0 + r, kvh, init ? l_tot[r] : 0.0f, acc_tot[r]);
    }
}

/* Flash-Decoding job for n == 1: parallelizes across (kvh, chunk) so all cores stay busy
 * even when KV == 2, while still loading/unpacking each K and V only once per GQA-8 group. */
static void qsa_mha_tg1_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qsa_sparse_job *j = ctx;
    const xellm_config *c = j->fwd->cfg;
    const int H = c->n_head, KV = xellm_layer_kv_head(c, j->fwd->layer);
    const int D = xellm_layer_head_dim(c, j->fwd->layer);
    const int gqa = H / KV;
    const int n_sel = j->n_sel_arr[0];
    const int n_chunks = j->n_chunks;
    const int stride_p = D + 2;
    const int total = KV * n_chunks;
    const float *q_src = (j->kv_elem_bytes == 1 && j->q_had) ? j->q_had : j->query;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, total, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            const int kvh = idx / n_chunks;
            const int ch = idx - kvh * n_chunks;
            const int kp_lo = ch * QSA_CHUNK;
            const int kp_hi = kp_lo + QSA_CHUNK < n_sel ? kp_lo + QSA_CHUNK : n_sel;
            for (int g0 = 0; g0 < gqa; g0 += QSA_GQA_MAX) {
                const int nh = gqa - g0 < QSA_GQA_MAX ? gqa - g0 : QSA_GQA_MAX;
                const int h0 = kvh * gqa + g0;
                const float *q_ptrs[QSA_GQA_MAX];
                for (int r = 0; r < nh; r++)
                    q_ptrs[r] = q_src + (size_t)(h0 + r) * D;
                float mc[QSA_GQA_MAX], lc[QSA_GQA_MAX];
                float acc_c[QSA_GQA_MAX][XELLM_MAX_HEAD_DIM];
                qsa_mha_chunk_gqa(j, kvh, nh, q_ptrs, j->sel_all, kp_lo, kp_hi, mc, lc, acc_c);
                for (int r = 0; r < nh; r++) {
                    float *dst = j->part + ((size_t)ch * H + h0 + r) * stride_p;
                    dst[0] = mc[r];
                    dst[1] = lc[r];
                    memcpy(dst + 2, acc_c[r], (size_t)D * sizeof(float));
                }
            }
        }
    }
}

static void qsa_select_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qsa_sparse_job *j = ctx;
    const int n = j->fwd->n_tok;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, n, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            qsa_select_tok(j, t,
                           j->sel_all + (size_t)t * j->max_sel_per_tok,
                           &j->n_sel_arr[t],
                           j->scores_all + (size_t)t * j->max_full_p,
                           j->pids_all + (size_t)t * j->max_full_p,
                           0);
        }
    }
}

static void qsa_mha_pp_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    const qsa_sparse_job *j = ctx;
    const int n = j->fwd->n_tok;
    const int KV = xellm_layer_kv_head(j->fwd->cfg, j->fwd->layer);
    const int total = n * KV;
    int lo, hi;
    while (pool_next(j->fwd->engine->pool, total, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int t = idx / KV;
            int kvh = idx - t * KV;
            qsa_mha_kv_head(j, t, kvh,
                            j->sel_all + (size_t)t * j->max_sel_per_tok,
                            j->n_sel_arr[t]);
        }
    }
}

void ops_q4_qsa_attention(xellm_fwd_ctx *f, const float *cur, const float *q, const float *gate,
                          float *out, float *ws) {
    const xellm_config *c = f->cfg;
    const xellm_layer *L = f->layer_w;
    const int n = f->n_tok, E = c->n_embd, H = c->n_head;
    const int KV = xellm_layer_kv_head(c, f->layer);
    const int D = xellm_layer_head_dim(c, f->layer);
    const int a = f->kc_override ? -1 : f->session->attn_idx[f->layer];
    const int KP = c->indexer_kpool, ID = c->indexer_head_dim, IH = c->indexer_n_head;
    const int r_dim = c->rope_dim > 0 ? c->rope_dim : D;
    const double *ifreq = f->ifreq_override ? f->ifreq_override : f->engine->inv_freq;

    float *k_raw_cache  = f->idx_k_raw_override  ? f->idx_k_raw_override  : (a >= 0 && f->session->idx_k_raw  ? f->session->idx_k_raw[a]  : NULL);
    float *k_pool_cache = f->idx_k_pool_override ? f->idx_k_pool_override : (a >= 0 && f->session->idx_k_pool ? f->session->idx_k_pool[a] : NULL);
    if (KP > 0 && L->index_q_proj.w && L->index_k_proj.w && k_raw_cache && k_pool_cache) {
        xellm_arena wa = xellm_arena_init(ws, SIZE_MAX);
        float *idx_q = XELLM_ARENA_ALLOC(&wa, (size_t)n * IH * ID, float);
        float *idx_k = XELLM_ARENA_ALLOC(&wa, (size_t)n * ID, float);
        ops_quant(f, cur, E, E);
        mm_task t1[] = { { &L->index_q_proj, idx_q, IH * ID }, { &L->index_k_proj, idx_k, ID } };
        ops_mm(f, t1, 2);
        ops_q4_qsa_update_kpool(f, a, idx_k);

        int need_sparse = (f->pos0 + n) > c->indexer_top_k;
        if (!need_sparse) {
            ops_attention_ex(f, q, gate, 2 * H * D, out);
            return;
        }

        const float scale = c->attn_scale > 0.0f ? c->attn_scale : 1.0f / sqrtf((float)D);
        const float idx_scale = 1.0f / sqrtf((float)ID);
        const int n_top_pool = c->indexer_top_k / KP;
        const void *kc = f->kc_override ? f->kc_override : f->session->k_cache[a];
        const void *vc = f->vc_override ? f->vc_override : f->session->v_cache[a];
        const xellm_kv_fmt kv_fmt = f->kv_override_fmt_set ? f->kv_override_fmt : f->session->kv_fmt;
        const int eb = (kv_fmt == XELLM_KV_FMT_F32) ? 4 : (kv_fmt == XELLM_KV_FMT_F16 ? 2 : 1);

        if (n == 1) {
            int max_sel = c->indexer_top_k + KP;
            int max_full_p = (f->pos0 + 1) / KP;
            int *sel_pos  = XELLM_ARENA_ALLOC(&wa, max_sel, int);
            float *scores = XELLM_ARENA_ALLOC(&wa, max_full_p, float);
            int *pool_ids = XELLM_ARENA_ALLOC(&wa, max_full_p, int);
            int n_sel = 0;
            qsa_sparse_job j = {
                f, q, gate, out, idx_q, k_pool_cache, kc, vc, ifreq,
                sel_pos, &n_sel, scores, pool_ids, NULL, NULL, 0,
                (size_t)max_sel, max_full_p, n_top_pool, r_dim, eb, scale, idx_scale
            };
            qsa_select_tok(&j, 0, sel_pos, &n_sel, scores, pool_ids, 1);

            const int n_chunks = (n_sel + QSA_CHUNK - 1) / QSA_CHUNK;
            if (pool_size(f->engine->pool) > 1 && KV * n_chunks >= 2 && n_chunks > 1) {
                const int stride_p = D + 2;
                uint8_t *scratch = NULL;
                float *part = NULL, *q_had = NULL;
                for (int pass = 0; pass < 2; pass++) {
                    xellm_arena sa = xellm_arena_init(scratch, scratch ? SIZE_MAX : 0);
                    part = XELLM_ARENA_ALLOC(&sa, (size_t)n_chunks * (size_t)H * (size_t)stride_p, float);
                    if (eb == 1)
                        q_had = XELLM_ARENA_ALLOC(&sa, (size_t)H * (size_t)D, float);
                    if (pass == 0 && !(scratch = malloc(xellm_arena_size(&sa)))) goto tg1_seq;
                }
                if (eb == 1) {
                    const int gqa = H / KV;
                    memcpy(q_had, q, (size_t)H * (size_t)D * sizeof(float));
                    for (int h = 0; h < H; h++)
                        xellm_tq4_transform_q(q_had + (size_t)h * D, f->layer, h / gqa, D);
                }
                j.q_had = q_had;
                j.part = part;
                j.n_chunks = n_chunks;
                pool_run(f->engine->pool, qsa_mha_tg1_job, &j);

                const int gqa = H / KV;
                float acc_tot[XELLM_MAX_HEAD_DIM];
                for (int h = 0; h < H; h++) {
                    const float *p0 = part + (size_t)h * stride_p;
                    float m_tot = p0[0];
                    float l_tot = p0[1];
                    memcpy(acc_tot, p0 + 2, (size_t)D * sizeof(float));
                    for (int ch = 1; ch < n_chunks; ch++) {
                        const float *pc = part + ((size_t)ch * H + h) * stride_p;
                        float mc = pc[0], lc = pc[1];
                        float mn = m_tot > mc ? m_tot : mc;
                        float sp = qsa_exp_fast1(m_tot - mn);
                        float s_c = qsa_exp_fast1(mc - mn);
                        m_tot = mn;
                        l_tot = l_tot * sp + lc * s_c;
                        int d = 0;
#if defined(__AVX2__)
                        __m256 vsp = _mm256_set1_ps(sp), vsc = _mm256_set1_ps(s_c);
                        for (; d + 8 <= D; d += 8) {
                            __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(acc_tot + d), vsp);
                            _mm256_storeu_ps(acc_tot + d, _mm256_fmadd_ps(_mm256_loadu_ps(pc + 2 + d), vsc, a0));
                        }
#endif
                        for (; d < D; d++) acc_tot[d] = fmaf(pc[2 + d], s_c, acc_tot[d] * sp);
                    }
                    qsa_finalize_head(&j, 0, h, h / gqa, l_tot, acc_tot);
                }
                free(scratch);
                return;
            }
tg1_seq:
            for (int kvh = 0; kvh < KV; kvh++)
                qsa_mha_kv_head(&j, 0, kvh, sel_pos, n_sel);
            return;
        }

        const size_t max_sel_per_tok = (size_t)(c->indexer_top_k + KP);
        const int max_full_p = (f->pos0 + n) / KP + 1;
        uint8_t *scratch = NULL;
        int *sel_all = NULL, *n_sel_arr = NULL, *pids_all = NULL;
        float *scores_all = NULL;
        for (int pass = 0; pass < 2; pass++) {
            xellm_arena sa = xellm_arena_init(scratch, scratch ? SIZE_MAX : 0);
            sel_all    = XELLM_ARENA_ALLOC(&sa, (size_t)n * max_sel_per_tok, int);
            n_sel_arr  = XELLM_ARENA_ALLOC(&sa, n, int);
            scores_all = XELLM_ARENA_ALLOC(&sa, (size_t)n * (size_t)max_full_p, float);
            pids_all   = XELLM_ARENA_ALLOC(&sa, (size_t)n * (size_t)max_full_p, int);
            if (pass == 0 && !(scratch = malloc(xellm_arena_size(&sa)))) return;
        }

        qsa_sparse_job j = {
            f, q, gate, out, idx_q, k_pool_cache, kc, vc, ifreq,
            sel_all, n_sel_arr, scores_all, pids_all, NULL, NULL, 0,
            max_sel_per_tok, max_full_p, n_top_pool, r_dim, eb, scale, idx_scale
        };
        if (pool_size(f->engine->pool) > 1) {
            pool_run(f->engine->pool, qsa_select_job, &j);
            pool_run(f->engine->pool, qsa_mha_pp_job, &j);
        } else {
            for (int t = 0; t < n; t++) {
                qsa_select_tok(&j, t, sel_all + (size_t)t * max_sel_per_tok, &n_sel_arr[t],
                               scores_all + (size_t)t * max_full_p, pids_all + (size_t)t * max_full_p, 0);
                for (int kvh = 0; kvh < KV; kvh++)
                    qsa_mha_kv_head(&j, t, kvh, sel_all + (size_t)t * max_sel_per_tok, n_sel_arr[t]);
            }
        }
        free(scratch);
        return;
    }
    ops_attention_ex(f, q, gate, 2 * H * D, out);
}
