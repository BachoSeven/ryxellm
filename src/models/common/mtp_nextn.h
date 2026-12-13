/* Shared NextN MTP KV-reserve / flush / draft / accept harness. */
#ifndef LFMX_MTP_NEXTN_H
#define LFMX_MTP_NEXTN_H

#include "engine_int.h"

static inline int lfm_mtp_is_nextn(const lfm_model *m) {
    return m && (m->mtp.kind == LFM_MTP_QWEN35_NEXTN || m->mtp.kind == LFM_MTP_QWEN4EXP_NEXTN);
}

static inline int lfm_mtp_h_dim(const lfm_model *m) {
    if (!m) return 0;
    return m->mtp.kind == LFM_MTP_QWEN4EXP_NEXTN ? (m->cfg.hc_count * m->cfg.n_embd) : m->cfg.n_embd;
}

int  lfm_mtp_reserve_kv(lfm_session *s, int need);
int  lfm_mtp_ensure_h_buf(lfm_session *s, int need);
int  lfm_mtp_ensure_pend_buf(lfm_session *s, int need);
void lfm_mtp_flush_pending(lfm_session *s);
int  lfm_mtp_run_nextn(lfm_session *s, const int32_t *tok, const float *h_prev, int n,
                       int pos0, float *logits, float *h_next_out);

/* Per-model MTP step functions */
int  mtp_run_qwen35(lfm_session *s, const int32_t *tok, const float *h_prev, int n,
                    int pos0, float *logits, float *h_next_out);
int  mtp_run_qwen4exp(lfm_session *s, const int32_t *tok, const float *h_prev, int n,
                      int pos0, float *logits, float *h_next_out);
void lfm_mtp_post_proj_gemma4(lfm_session *s, float *h_next_out);
int  lfm_mtp_step_gemma4(lfm_session *s, int32_t tok, const float *h_prev, int pos_q,
                         int kv_limit, float *logits, float *h_next_out);

#endif
