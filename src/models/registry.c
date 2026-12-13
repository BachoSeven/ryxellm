#include "registry.h"
#include "mtp_nextn.h"

int run_chunk_default(struct lfm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits);
int run_chunk_inkling2(struct lfm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits);
int run_chunk_qwen4exp(struct lfm_fwd_ctx *f, const int32_t *tok, const float *embd, float *logits);

static const lfm_model_spec g_model_specs[] = {
    [ARCH_LFM2] = {
        .prof = {
            .name               = "lfm2",
            .chat_style         = LFM_CHAT_CHATML,
            .gpu_batch_cap      = 1024,
            .gpu_min_n          = 0,
            .gpu_min_n_repacked = 0,
            .default_act_f16    = 1,
            .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
            .has_embedded_nextn = 0,
            .mtp_default_draft  = 0,
        },
        .run_chunk = run_chunk_default,
        .mtp_run   = NULL,
    },
    [ARCH_GEMMA4] = {
        .prof = {
            .name               = "gemma4",
            .chat_style         = LFM_CHAT_GEMMA4,
            .gpu_batch_cap      = 1024,
            .gpu_min_n          = 0,
            .gpu_min_n_repacked = 0,
            .default_act_f16    = 1,
            .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
            .has_embedded_nextn = 0,
            .mtp_default_draft  = 4,
        },
        .run_chunk = run_chunk_default,
        .mtp_run   = NULL,
    },
    [ARCH_QWEN35] = {
        .prof = {
            .name               = "qwen35",
            .chat_style         = LFM_CHAT_QWEN35,
            .gpu_batch_cap      = 1024,
            .gpu_min_n          = 0,
            .gpu_min_n_repacked = 0,
            .default_act_f16    = 1,
            .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
            .has_embedded_nextn = 1,
            .mtp_default_draft  = 1,
        },
        .run_chunk = run_chunk_default,
        .mtp_run   = mtp_run_qwen35,
    },
    [ARCH_INKLING2] = {
        .prof = {
            .name               = "inkling2",
            .chat_style         = LFM_CHAT_INKLING2,
            .gpu_batch_cap      = 512,
            .gpu_min_n          = 48,
            .gpu_min_n_repacked = 32,
            .default_act_f16    = 1,
            .repack_exps_auto   = LFM_REPACK_EXPS_ALL,
            .has_embedded_nextn = 0,
            .mtp_default_draft  = 0,
        },
        .run_chunk = run_chunk_inkling2,
        .mtp_run   = NULL,
    },
    [ARCH_INKLING2_LOOP] = {
        .prof = {
            .name               = "inkling2_loop",
            .chat_style         = LFM_CHAT_INKLING2,
            .gpu_batch_cap      = 512,
            .gpu_min_n          = 48,
            .gpu_min_n_repacked = 32,
            .default_act_f16    = 1,
            .repack_exps_auto   = LFM_REPACK_EXPS_CORE,
            .has_embedded_nextn = 0,
            .mtp_default_draft  = 0,
        },
        .run_chunk = run_chunk_inkling2,
        .mtp_run   = NULL,
    },
    [ARCH_QWEN4EXP] = {
        .prof = {
            .name               = "qwen4exp",
            .chat_style         = LFM_CHAT_QWEN4,
            .gpu_batch_cap      = 1024,
            .gpu_min_n          = 48,
            .gpu_min_n_repacked = 0,
            .default_act_f16    = 1,
            .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
            .has_embedded_nextn = 1,
            .mtp_default_draft  = 1,
        },
        .run_chunk = run_chunk_qwen4exp,
        .mtp_run   = mtp_run_qwen4exp,
    },
};

static const lfm_model_spec SPEC_QWEN35_HAD = {
    .prof = {
        .name               = "qwen35",
        .chat_style         = LFM_CHAT_QWEN35,
        .gpu_batch_cap      = 512,
        .gpu_min_n          = 20,
        .gpu_min_n_repacked = 0,
        .default_act_f16    = 0,
        .repack_exps_auto   = LFM_REPACK_EXPS_OFF,
        .has_embedded_nextn = 1,
        .mtp_default_draft  = 3,
    },
    .run_chunk = run_chunk_default,
    .mtp_run   = mtp_run_qwen35,
};

const lfm_model_spec *lfm_model_spec_by_arch(lfm_arch arch) {
    int idx = (int)arch;
    if (idx < 0 || idx >= (int)(sizeof(g_model_specs) / sizeof(g_model_specs[0])))
        idx = ARCH_LFM2;
    return &g_model_specs[idx];
}

const lfm_model_spec *lfm_model_spec_for(const lfm_model *m) {
    if (!m) return &g_model_specs[ARCH_LFM2];
    if (m->cfg.arch == ARCH_QWEN35 && m->had_block > 0) return &SPEC_QWEN35_HAD;
    return lfm_model_spec_by_arch(m->cfg.arch);
}

const lfm_arch_profile *lfm_arch_profile_for(const lfm_model *m) {
    return &lfm_model_spec_for(m)->prof;
}

float lfm_mtp_auto_p_min(int max_mtp) {
    return max_mtp > 1 ? 0.5f : 0.0f;
}
