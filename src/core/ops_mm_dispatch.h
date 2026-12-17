/* Shared quantized matmul / MoE dot-product dispatch helpers. */
#ifndef XELLM_OPS_MM_DISPATCH_H
#define XELLM_OPS_MM_DISPATCH_H

#include "engine_int.h"

static inline int q4_gpu_f16_active(const xellm_fwd_ctx *f) {
    return f->cfg->arch == ARCH_QWEN4EXP && !fw_had_block(f) &&
           xellm_engine_gpu_active(f->engine) && f->engine->act_f16 && !f->engine->fp16 &&
           (f->engine->gpu_mode == 2 || f->n_tok >= f->engine->gpu_min_n);
}

static inline void mm_repack_steps(int type, int nb, size_t *qs_step, size_t *d_step) {
    switch (type) {
    case GT_Q8_0:   *qs_step = (size_t)nb * 256; *d_step = (size_t)nb * 8;       break;
    case GT_BF16:   *qs_step = (size_t)nb * QK * 8 * sizeof(uint16_t); *d_step = 0; break;
    case GT_Q4_1:   *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 16;      break;
    case GT_Q4_K:   *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 16;      break;
    case GT_Q5_K:   *qs_step = (size_t)nb * 160; *d_step = (size_t)nb * 10;      break;
    case GT_Q6_K:   *qs_step = (size_t)nb * 256; *d_step = (size_t)(nb / 8) * 72; break;
    case GT_PTQ1_0: *qs_step = (size_t)nb * 64;  *d_step = (size_t)(nb / 4) * 8; break;
    case GT_NVFP4:  *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 8;       break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 8;       break;
    default:        *qs_step = (size_t)nb * 128; *d_step = (size_t)nb * 8;       break;
    }
}

static inline void mm_dot8(const xellm_engine *e, int type, int nb, const uint8_t *wqs, const uint16_t *wd,
                           const block_q8 *qa, float out[8]) {
    switch (type) {
    case GT_Q8_0:   dot8_q8_0(nb, wqs, wd, qa, out);   break;
    case GT_BF16:   dot8_bf16(nb, wqs, wd, qa, out);   break;
    case GT_Q4_1:
    case GT_Q4_K:   dot8_q4_1(nb, wqs, wd, qa, out);   break;
    case GT_Q5_K:   dot8_q5_K(nb, wqs, wd, qa, out);   break;
    case GT_Q6_K:   dot8_q6_K(nb, wqs, wd, qa, out);   break;
    case GT_PTQ1_0: dot8_ptq1_0(nb, wqs, wd, qa, out); break;
    case GT_NVFP4:  dot8_nvfp4(nb, wqs, wd, qa, out);  break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: dot8_iq4_nl(nb, wqs, wd, qa, out); break;
    default:        e->dot8(nb, wqs, wd, qa, out);     break;
    }
}

static inline void mm_dot16(const xellm_engine *e, int type, int nb, const uint8_t *wqs0, const uint16_t *wd0,
                            const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *qa, float out[16]) {
    switch (type) {
    case GT_Q8_0:   dot16_q8_0(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_BF16:   dot16_bf16(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_Q4_1:
    case GT_Q4_K:   dot16_q4_1(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_Q5_K:   dot16_q5_K(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_Q6_K:   dot16_q6_K(nb, wqs0, wd0, wqs1, wd1, qa, out);   break;
    case GT_PTQ1_0: dot16_ptq1_0(nb, wqs0, wd0, wqs1, wd1, qa, out); break;
    case GT_NVFP4:  dot16_nvfp4(nb, wqs0, wd0, wqs1, wd1, qa, out);  break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: dot16_iq4_nl(nb, wqs0, wd0, wqs1, wd1, qa, out); break;
    default:        e->dot16(nb, wqs0, wd0, wqs1, wd1, qa, out);     break;
    }
}

static inline void mm_gemm8(const xellm_engine *e, int type, int nb, const uint8_t *wqs, const uint16_t *wd,
                            const block_q8 *qa, int qstride, int nbt, float *yt, int ld, int r_off, int take) {
    switch (type) {
    case GT_Q8_0:   gemm8_q8_0(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_BF16:   gemm8_bf16(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_Q4_1:
    case GT_Q4_K:   gemm8_q4_1(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_Q5_K:   gemm8_q5_K(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_Q6_K:   gemm8_q6_K(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);   break;
    case GT_PTQ1_0: gemm8_ptq1_0(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take); break;
    case GT_NVFP4:  gemm8_nvfp4(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);  break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: gemm8_iq4_nl(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take); break;
    default:        e->gemm8(nb, wqs, wd, qa, qstride, nbt, yt, ld, r_off, take);     break;
    }
}

static inline void mm_gemm16(const xellm_engine *e, int type, int nb, const uint8_t *wqs0, const uint16_t *wd0,
                             const uint8_t *wqs1, const uint16_t *wd1,
                             const block_q8 *qa, int qstride, int nbt, float *yt, int ld) {
    switch (type) {
    case GT_Q8_0:   gemm16_q8_0(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_BF16:   gemm16_bf16(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_Q4_1:
    case GT_Q4_K:   gemm16_q4_1(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_Q5_K:   gemm16_q5_K(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_Q6_K:   gemm16_q6_K(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);   break;
    case GT_PTQ1_0: gemm16_ptq1_0(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld); break;
    case GT_NVFP4:  gemm16_nvfp4(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);  break;
    case GT_IQ4_NL:
    case GT_IQ4_XS: gemm16_iq4_nl(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld); break;
    default:        e->gemm16(nb, wqs0, wd0, wqs1, wd1, qa, qstride, nbt, yt, ld);     break;
    }
}

static inline int moe_dot2xN_supported(int type) {
    return type == GT_IQ4_NL || type == GT_IQ4_XS || type == GT_Q4_K ||
           type == GT_NVFP4  || type == GT_Q8_0   || type == GT_Q4_0;
}

static inline void moe_dot2xN_q8(const xellm_engine *e, int type, int nb, const void *w_row,
                                 const block_q8 *aq, int astride, int ntok, float out[][2]) {
    if (type == GT_IQ4_NL) {
        dot2xN_iq4_nl_q8(nb, (const block_iq4_nl *)w_row, nb, aq, astride, ntok, out);
    } else if (type == GT_IQ4_XS) {
        dot2xN_iq4_xs_q8(nb, (const block_iq4_xs *)w_row, nb, aq, astride, ntok, out);
    } else if (type == GT_Q4_K) {
        dot2xN_q4_K_q8(nb, (const block_q4_K *)w_row, nb, aq, astride, ntok, out);
    } else if (type == GT_NVFP4) {
        dot2xN_nvfp4_q8(nb / 2, (const block_nvfp4 *)w_row, nb / 2, aq, astride, ntok, out);
    } else if (type == GT_Q8_0) {
        dot2xN_q8_0_q8(nb, (const block_q8_0 *)w_row, nb, aq, astride, ntok, out);
    } else {
        e->dot2xN(nb, (const block_q4_0 *)w_row, nb, aq, astride, ntok, out);
    }
}

static inline void moe_dot4_q8(int type, int nb, const void *w_row, const block_q8 *aq, float out[4]) {
    if (type == GT_IQ4_NL) {
        dot4_iq4_nl_q8(nb, (const block_iq4_nl *)w_row, nb, aq, out);
    } else if (type == GT_IQ4_XS) {
        dot4_iq4_xs_q8(nb, (const block_iq4_xs *)w_row, nb, aq, out);
    } else if (type == GT_Q4_K) {
        dot4_q4_K_q8(nb, (const block_q4_K *)w_row, nb, aq, out);
    } else if (type == GT_NVFP4) {
        dot4_nvfp4_q8(nb / 2, (const block_nvfp4 *)w_row, nb / 2, aq, out);
    } else if (type == GT_Q8_0) {
        dot4_q8_0_q8(nb, (const block_q8_0 *)w_row, nb, aq, out);
    } else if (type == GT_Q4_0) {
        dot4_q4_0_avx2(nb, (const block_q4_0 *)w_row, nb, aq, out);
    } else {
        size_t rb = gguf_row_bytes(type, nb * QK);
        float tmp[4096];
        for (int k = 0; k < 4; k++) {
            quant_dequant_row(type, (const uint8_t *)w_row + (size_t)k * rb, tmp, nb * QK);
            float s = 0.0f;
            for (int b = 0; b < nb; b++) {
                float bd = 0.0f;
                for (int i = 0; i < QK; i++) bd += tmp[b * QK + i] * aq[b].qs[i];
                s += bd * aq[b].d;
            }
            out[k] = s;
        }
    }
}

static inline float moe_dot1_q8(int type, int nb, const void *w_row, const block_q8 *aq) {
    if (type == GT_IQ4_NL) return dot_iq4_nl_q8(nb, (const block_iq4_nl *)w_row, aq);
    if (type == GT_IQ4_XS) return dot_iq4_xs_q8(nb, (const block_iq4_xs *)w_row, aq);
    if (type == GT_Q4_K)   return dot_q4_K_q8(nb, (const block_q4_K *)w_row, aq);
    if (type == GT_NVFP4)  return dot_nvfp4_q8(nb / 2, (const block_nvfp4 *)w_row, aq);
    if (type == GT_Q8_0)   return dot_q8_0_q8(nb, (const block_q8_0 *)w_row, aq);
    if (type == GT_Q4_0)   return dot_q4_0_ref(nb, (const block_q4_0 *)w_row, aq);
    float tmp[4096];
    quant_dequant_row(type, w_row, tmp, nb * QK);
    float s = 0.0f;
    for (int b = 0; b < nb; b++) {
        float bd = 0.0f;
        for (int i = 0; i < QK; i++) bd += tmp[b * QK + i] * aq[b].qs[i];
        s += bd * aq[b].d;
    }
    return s;
}

#endif
