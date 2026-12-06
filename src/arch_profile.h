/* Declarative per-architecture defaults and policy table. */
#ifndef LFMX_ARCH_PROFILE_H
#define LFMX_ARCH_PROFILE_H

#include "chat_fmt.h"
#include "model.h"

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

const lfm_arch_profile *lfm_arch_profile_for(const lfm_model *m);
float lfm_mtp_auto_p_min(int max_mtp);

#endif
