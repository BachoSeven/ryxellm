/* Declarative model registry: arch profile, forward/MTP ops, and chat style. */
#ifndef LFMX_MODELS_REGISTRY_H
#define LFMX_MODELS_REGISTRY_H

#include "chat_fmt.h"
#include "model.h"

struct lfm_fwd_ctx;
struct lfm_session;

typedef struct lfm_arch_profile {
    const char *name;
    lfm_chat_style chat_style;
    int gpu_batch_cap;
    int gpu_min_n;
    int gpu_min_n_repacked;
    int default_act_f16;
    int repack_exps_auto;
    int has_embedded_nextn;
    int mtp_default_draft;
} lfm_arch_profile;

typedef struct lfm_model_spec {
    lfm_arch_profile prof;
    int (*run_chunk)(struct lfm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits);
    int (*mtp_run)(struct lfm_session *s, const int32_t *tok, const float *h_prev, int n,
                   int pos0, float *logits, float *h_next_out);
} lfm_model_spec;

const lfm_model_spec *lfm_model_spec_for(const lfm_model *m);
const lfm_model_spec *lfm_model_spec_by_arch(lfm_arch arch);
const lfm_arch_profile *lfm_arch_profile_for(const lfm_model *m);
static inline lfm_chat_style lfm_model_chat_style(const lfm_model *m) {
    return lfm_arch_profile_for(m)->chat_style;
}

#endif
