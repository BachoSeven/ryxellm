/* Shared NextN MTP KV-reserve / flush / draft / accept harness. */
#ifndef XELLM_MTP_NEXTN_H
#define XELLM_MTP_NEXTN_H

#include "engine_int.h"

static inline int xellm_mtp_is_nextn(const xellm_model *m) {
    return m && (m->mtp.kind == XELLM_MTP_QWEN35_NEXTN || m->mtp.kind == XELLM_MTP_QWEN4EXP_NEXTN);
}

static inline int xellm_mtp_h_dim(const xellm_model *m) {
    if (!m) return 0;
    return m->mtp.kind == XELLM_MTP_QWEN4EXP_NEXTN ? (m->cfg.hc_count * m->cfg.n_embd) : m->cfg.n_embd;
}

int  xellm_mtp_reserve_kv(xellm_session *s, int need);
int  xellm_mtp_ensure_h_buf(xellm_session *s, int need);
int  xellm_mtp_ensure_pend_buf(xellm_session *s, int need);
void xellm_mtp_flush_pending(xellm_session *s);
int  xellm_mtp_run_nextn(xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                       int pos0, float *logits, float *h_next_out);

/* Per-model MTP step functions */
int  mtp_run_qwen35(xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                    int pos0, float *logits, float *h_next_out);
int  mtp_run_qwen4exp(xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                      int pos0, float *logits, float *h_next_out);
void xellm_mtp_post_proj_gemma4(xellm_session *s, float *h_next_out);
int  xellm_mtp_step_gemma4(xellm_session *s, int32_t tok, const float *h_prev, int pos_q,
                         int kv_limit, float *logits, float *h_next_out);

#endif
