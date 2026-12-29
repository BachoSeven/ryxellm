#include "model_spec.h"
#include "engine_int.h"
#include "mtp.h"
#include "gemma4/gemma4.h"
#include "inkling2/inkling2.h"
#include "qwen35/qwen35.h"
#include "qwen4/qwen4.h"

static const xellm_model_spec g_model_specs[] = {
    [ARCH_LFM2] = {
        .prof = {
            .name               = "lfm2",
            .chat_style         = XELLM_CHAT_CHATML,
            .gpu_batch_cap      = 1024,
            .gpu_min_n          = 32,
            .gpu_min_n_repacked = 0,
            .default_act_f16    = 1,
            .repack_exps_auto   = XELLM_REPACK_EXPS_OFF,
            .has_embedded_nextn = 0,
            .mtp_default_draft  = 0,
            .prefer_dspark      = 1,
        },
        .run_chunk = run_chunk_default,
        .mtp_run   = NULL,
    },
    [ARCH_GEMMA4] = {
        .prof = {
            .name               = "gemma4",
            .chat_style         = XELLM_CHAT_GEMMA4,
            .gpu_batch_cap      = 512,
            .gpu_min_n          = 16,
            .gpu_min_n_repacked = 0,
            .default_act_f16    = 1,
            .repack_exps_auto   = XELLM_REPACK_EXPS_OFF,
            .has_embedded_nextn = 0,
            .mtp_default_draft  = 4,
        },
        .run_chunk     = run_chunk_default,
        .buf_per_tok   = NULL,
        .sconv_stride  = NULL,
        .mtp_run       = NULL,
        .mtp_step      = xellm_mtp_step_gemma4,
        .mtp_post_proj = xellm_mtp_post_proj_gemma4,
    },
    [ARCH_QWEN35] = {
        .prof = {
            .name               = "qwen35",
            .chat_style         = XELLM_CHAT_QWEN35,
            .gpu_batch_cap      = 512,
            .gpu_min_n          = 16,
            .gpu_min_n_repacked = 0,
            .default_act_f16    = 1,
            .repack_exps_auto   = XELLM_REPACK_EXPS_OFF,
            .has_embedded_nextn = 1,
            .mtp_default_draft  = 1,
        },
        .run_chunk = run_chunk_default,
        .mtp_run   = mtp_run_qwen35,
    },
    [ARCH_INKLING2] = {
        .prof = {
            .name               = "inkling2",
            .chat_style         = XELLM_CHAT_INKLING2,
            .gpu_batch_cap      = 512,
            .gpu_min_n          = 48,
            .gpu_min_n_repacked = 32,
            .default_act_f16    = 1,
            .repack_exps_auto   = XELLM_REPACK_EXPS_ALL,
            .has_embedded_nextn = 0,
            .mtp_default_draft  = 0,
        },
        .run_chunk    = run_chunk_inkling2,
        .buf_per_tok  = xellm_ink_buf_per_tok_engine,
        .sconv_stride = xellm_ink_sconv_stride,
        .mtp_run      = NULL,
    },
    [ARCH_INKLING2_LOOP] = {
        .prof = {
            .name               = "inkling2_loop",
            .chat_style         = XELLM_CHAT_INKLING2,
            .gpu_batch_cap      = 512,
            .gpu_min_n          = 48,
            .gpu_min_n_repacked = 32,
            .default_act_f16    = 1,
            .repack_exps_auto   = XELLM_REPACK_EXPS_ALL,
            .has_embedded_nextn = 0,
            .mtp_default_draft  = 0,
        },
        .run_chunk    = run_chunk_inkling2,
        .buf_per_tok  = xellm_ink_buf_per_tok_engine,
        .sconv_stride = xellm_ink_sconv_stride,
        .mtp_run      = NULL,
    },
    [ARCH_QWEN4EXP] = {
        .prof = {
            .name               = "qwen4exp",
            .chat_style         = XELLM_CHAT_QWEN4,
            .gpu_batch_cap      = 1024,
            .gpu_min_n          = 48,
            .gpu_min_n_repacked = 0,
            .default_act_f16    = 1,
            .repack_exps_auto   = XELLM_REPACK_EXPS_OFF,
            .has_embedded_nextn = 1,
            .mtp_default_draft  = 1,
        },
        .run_chunk   = run_chunk_qwen4exp,
        .buf_per_tok = xellm_q4_buf_per_tok,
        .mtp_run     = mtp_run_qwen4exp,
    },
};

static const xellm_model_spec SPEC_QWEN35_HAD = {
    .prof = {
        .name               = "qwen35",
        .chat_style         = XELLM_CHAT_QWEN35,
        .gpu_batch_cap      = 512,
        .gpu_min_n          = 20,
        .gpu_min_n_repacked = 0,
        .default_act_f16    = 0,
        .repack_exps_auto   = XELLM_REPACK_EXPS_OFF,
        .has_embedded_nextn = 1,
        .mtp_default_draft  = 3,
    },
    .run_chunk = run_chunk_default,
    .mtp_run   = mtp_run_qwen35,
};

const xellm_model_spec *xellm_model_spec_by_arch(xellm_arch arch) {
    int idx = (int)arch;
    if (idx < 0 || idx >= (int)(sizeof(g_model_specs) / sizeof(g_model_specs[0])))
        idx = ARCH_LFM2;
    return &g_model_specs[idx];
}

const xellm_model_spec *xellm_model_spec_for(const xellm_model *m) {
    if (!m) return &g_model_specs[ARCH_LFM2];
    if (m->cfg.arch == ARCH_QWEN35 && m->had_block > 0) return &SPEC_QWEN35_HAD;
    return xellm_model_spec_by_arch(m->cfg.arch);
}

const xellm_arch_profile *xellm_arch_profile_for(const xellm_model *m) {
    return &xellm_model_spec_for(m)->prof;
}
