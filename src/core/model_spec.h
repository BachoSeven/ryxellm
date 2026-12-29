/* Declarative model spec: arch profile, forward/sizing/MTP hooks, and chat style. */
#ifndef XELLM_CORE_MODEL_SPEC_H
#define XELLM_CORE_MODEL_SPEC_H

#include "chat_fmt.h"
#include "model.h"

struct xellm_engine;
struct xellm_fwd_ctx;
struct xellm_session;

typedef struct xellm_arch_profile {
    const char *name;
    xellm_chat_style chat_style;
    int gpu_batch_cap;
    int gpu_min_n;
    int gpu_min_n_repacked;
    int default_act_f16;
    int repack_exps_auto;
    int has_embedded_nextn;
    int mtp_default_draft;
    int prefer_dspark;
} xellm_arch_profile;

typedef struct xellm_model_spec {
    xellm_arch_profile prof;
    int (*run_chunk)(struct xellm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits);
    size_t (*buf_per_tok)(const struct xellm_engine *e);
    int (*sconv_stride)(const xellm_config *c);
    int (*mtp_run)(struct xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                   int pos0, float *logits, float *h_next_out);
    int (*mtp_step)(struct xellm_session *s, int32_t tok, const float *h_prev, int pos_q,
                    int kv_limit, float *logits, float *h_next_out);
    void (*mtp_post_proj)(struct xellm_session *s, float *h_next_out);
} xellm_model_spec;

const xellm_model_spec *xellm_model_spec_for(const xellm_model *m);
const xellm_model_spec *xellm_model_spec_by_arch(xellm_arch arch);
const xellm_arch_profile *xellm_arch_profile_for(const xellm_model *m);
static inline xellm_chat_style xellm_model_chat_style(const xellm_model *m) {
    return xellm_arch_profile_for(m)->chat_style;
}

#endif
