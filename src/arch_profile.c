#include "arch_profile.h"

static const lfm_arch_profile PROF_LFM2 = {
    .name               = "lfm2",
    .chat_style         = LFM_CHAT_CHATML,
    .gpu_batch_cap      = 1024,
    .gpu_min_n          = 0,
    .gpu_min_n_repacked = 0,
    .default_act_f16    = 1,
    .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
    .has_embedded_nextn = 0,
    .mtp_default_draft  = 0,
};

static const lfm_arch_profile PROF_QWEN35 = {
    .name               = "qwen35",
    .chat_style         = LFM_CHAT_QWEN35,
    .gpu_batch_cap      = 1024,
    .gpu_min_n          = 0,
    .gpu_min_n_repacked = 0,
    .default_act_f16    = 1,
    .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
    .has_embedded_nextn = 1,
    .mtp_default_draft  = 1,
};

static const lfm_arch_profile PROF_QWEN35_HAD = {
    .name               = "qwen35",
    .chat_style         = LFM_CHAT_QWEN35,
    .gpu_batch_cap      = 512,
    .gpu_min_n          = 20,
    .gpu_min_n_repacked = 0,
    .default_act_f16    = 0,
    .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
    .has_embedded_nextn = 1,
    .mtp_default_draft  = 3,
};

static const lfm_arch_profile PROF_GEMMA4 = {
    .name               = "gemma4",
    .chat_style         = LFM_CHAT_GEMMA4,
    .gpu_batch_cap      = 1024,
    .gpu_min_n          = 0,
    .gpu_min_n_repacked = 0,
    .default_act_f16    = 1,
    .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
    .has_embedded_nextn = 0,
    .mtp_default_draft  = 4,
};

static const lfm_arch_profile PROF_INKLING2 = {
    .name               = "inkling2",
    .chat_style         = LFM_CHAT_INKLING2,
    .gpu_batch_cap      = 512,
    .gpu_min_n          = 48,
    .gpu_min_n_repacked = 32,
    .default_act_f16    = 1,
    .repack_exps_auto   = LFM_REPACK_EXPS_ALL,
    .has_embedded_nextn = 0,
    .mtp_default_draft  = 0,
};

static const lfm_arch_profile PROF_INKLING2_LOOP = {
    .name               = "inkling2_loop",
    .chat_style         = LFM_CHAT_INKLING2,
    .gpu_batch_cap      = 512,
    .gpu_min_n          = 48,
    .gpu_min_n_repacked = 32,
    .default_act_f16    = 1,
    .repack_exps_auto   = LFM_REPACK_EXPS_CORE,
    .has_embedded_nextn = 0,
    .mtp_default_draft  = 0,
};

static const lfm_arch_profile PROF_QWEN4EXP = {
    .name               = "qwen4exp",
    .chat_style         = LFM_CHAT_QWEN35,
    .gpu_batch_cap      = 1024,
    .gpu_min_n          = 48,
    .gpu_min_n_repacked = 0,
    .default_act_f16    = 1,
    .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
    .has_embedded_nextn = 1,
    .mtp_default_draft  = 1,
};

const lfm_arch_profile *lfm_arch_profile_for(const lfm_model *m) {
    if (!m) return &PROF_LFM2;
    switch (m->cfg.arch) {
    case ARCH_GEMMA4:        return &PROF_GEMMA4;
    case ARCH_QWEN35:        return m->had_block > 0 ? &PROF_QWEN35_HAD : &PROF_QWEN35;
    case ARCH_INKLING2:      return &PROF_INKLING2;
    case ARCH_INKLING2_LOOP: return &PROF_INKLING2_LOOP;
    case ARCH_QWEN4EXP:      return &PROF_QWEN4EXP;
    case ARCH_LFM2:
    default:                 return &PROF_LFM2;
    }
}

float lfm_mtp_auto_p_min(int max_mtp) {
    return max_mtp > 1 ? 0.5f : 0.0f;
}
