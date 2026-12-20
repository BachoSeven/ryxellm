/* Quantized block formats and kernels (Q4_0, Q4_1, Q5_K, Q8_0, Q6_K, Q8 activations). */
#ifndef XELLM_QUANT_H
#define XELLM_QUANT_H
#include <stddef.h>
#include <stdint.h>

#define QK 32
#define QK_PTQ1_0 128
#define QK_NVFP4 64
#define QK_NVFP4_SUB 16

/* Five-trit bytes in 16- and 8-wide planes, then two four-trit bytes; scale last. */
typedef struct { uint8_t qs[24], qh[2]; uint16_t d; } block_ptq1_0;
_Static_assert(sizeof(block_ptq1_0) == 28, "ptq1_0 size");
void dequant_row_ptq1_0(const block_ptq1_0 *x, float *y, int n);
/* nb counts 128-weight blocks. Activations stay in float, without quantization. */
float dot_ptq1_0_f32_ref(int nb, const block_ptq1_0 *w, const float *a);
float dot_ptq1_0_f32(int nb, const block_ptq1_0 *w, const float *a);

typedef struct { uint16_t d; uint8_t qs[16]; } block_q4_0;                          /* 18 bytes */
typedef struct { uint16_t d; uint8_t qs[16]; } block_iq4_nl;                        /* 18 bytes */
typedef struct { uint8_t d[4]; uint8_t qs[32]; } block_nvfp4;                        /* 36 bytes */
typedef struct { uint16_t d, m; uint8_t qs[16]; } block_q4_1;                       /* 20 bytes */
typedef struct { uint16_t d; uint8_t qh[4], qs[16]; } block_q5_0;                   /* 22 bytes */
typedef struct { uint16_t d, m; uint8_t qh[4], qs[16]; } block_q5_1;                /* 24 bytes */
typedef struct { uint16_t d; int8_t qs[QK]; } block_q8_0;                           /* 34 bytes, weights */
typedef struct { float d; int16_t sigma; int8_t qs[QK]; } block_q8;                 /* 40 bytes, activations */
typedef struct { float d; int8_t qs[QK_PTQ1_0]; } block_q8_128;                      /* 132 bytes, PTQ1_0 activations */
typedef struct { uint16_t d, dmin; uint8_t scales[12], qs[128]; } block_q4_K; /* 144 bytes */
typedef struct { uint16_t d, dmin; uint8_t scales[12], qh[32], qs[128]; } block_q5_K; /* 176 bytes */
typedef struct { uint8_t ql[128], qh[64]; int8_t sc[16]; uint16_t d; } block_q6_K;  /* 210 bytes */
typedef struct { uint16_t d, scales_h; uint8_t scales_l[4], qs[128]; } block_iq4_xs; /* 136 bytes */

_Static_assert(sizeof(block_q4_0) == 18, "q4_0 size");
_Static_assert(sizeof(block_iq4_nl) == 18, "iq4_nl size");
_Static_assert(sizeof(block_nvfp4) == 36, "nvfp4 size");
_Static_assert(sizeof(block_q4_1) == 20, "q4_1 size");
_Static_assert(sizeof(block_q5_0) == 22, "q5_0 size");
_Static_assert(sizeof(block_q5_1) == 24, "q5_1 size");
_Static_assert(sizeof(block_q8_0) == 34, "q8_0 size");
_Static_assert(sizeof(block_q4_K) == 144, "q4_K size");
_Static_assert(sizeof(block_q5_K) == 176, "q5_K size");
_Static_assert(sizeof(block_q6_K) == 210, "q6_K size");
_Static_assert(sizeof(block_iq4_xs) == 136, "iq4_xs size");

/* 8-row repacked 2-bit ternary weights x Q8 activations (nb32 = in / QK). */
void  repack_ptq1_0(const block_ptq1_0 *w, int nb32, int out, uint8_t *qs_dst, uint16_t *d_dst);
void  dot8_ptq1_0(int nb32, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void  dot16_ptq1_0(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                   const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void  gemm8_ptq1_0(int nb32, const uint8_t *wqs, const uint16_t *wd,
                   const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void  gemm16_ptq1_0(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                    const uint8_t *wqs1, const uint16_t *wd1,
                    const block_q8 *a, int astride, int ntok, float *y, int ldy);

float  lf_f16_to_f32(uint16_t h);
uint16_t lf_f32_to_f16(float f);

/* activations: n must be a multiple of QK */
void quantize_q8(const float *x, block_q8 *y, int n);

/* reference quantizer / dequantizers */
void quantize_row_q4_0(const float *x, block_q4_0 *y, int n);
void dequant_row_q4_0(const block_q4_0 *x, float *y, int n);
void quantize_row_q4_1(const float *x, block_q4_1 *y, int n);
void dequant_row_q4_1(const block_q4_1 *x, float *y, int n);
void dequant_row_q5_0(const block_q5_0 *x, float *y, int n);
void dequant_row_q5_1(const block_q5_1 *x, float *y, int n);
void dequant_row_q4_K(const block_q4_K *x, float *y, int n);
void dequant_row_q5_K(const block_q5_K *x, float *y, int n);
void dequant_row_q6_K(const block_q6_K *x, float *y, int n);
void dequant_row_iq4_nl(const block_iq4_nl *x, float *y, int n);
void dequant_row_iq4_xs(const block_iq4_xs *x, float *y, int n);
float ue4m3_to_f32(uint8_t x);
void dequant_row_nvfp4(const block_nvfp4 *x, float *y, int n);
void quant_dequant_row(int type, const void *x, float *y, int n);

/* dot of one Q4_0 weight row with one Q8 activation row, nb = n / QK blocks */
typedef float (*dot_q4_fn)(int nb, const block_q4_0 *w, const block_q8 *a);
float dot_q4_0_ref(int nb, const block_q4_0 *w, const block_q8 *a);
float dot_q4_0_avx2(int nb, const block_q4_0 *w, const block_q8 *a);
float dot_q4_0_vnni(int nb, const block_q4_0 *w, const block_q8 *a);
int   quant_have_avx2(void);
int   quant_have_vnni(void);
/* best available kernel unless overridden by XELLM_KERNEL=ref|avx2|vnni */
dot_q4_fn quant_pick_q4_kernel(const char **name);

/* Four weight rows at once (rows are `stride` blocks apart) against one activation row. Gives each
 * row exactly the result of the single-row kernel (independent chains hide the fma latency). */
typedef void (*dot4_q4_fn)(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]);
void dot4_q4_0_ref(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]);
void dot4_q4_0_avx2(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]);
void dot4_q4_0_vnni(int nb, const block_q4_0 *w, int stride, const block_q8 *a, float out[4]);
dot4_q4_fn quant_pick_q4_kernel4(void);          /* same selection (and XELLM_KERNEL override) as above */

/* Two weight rows x four activation tokens at once for prefill: unpacks each Q4_0 block once for 4 tokens. */
typedef void (*dot2x4_q4_fn)(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]);
void dot2x4_q4_0_ref(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]);
void dot2x4_q4_0_avx2(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]);
void dot2x4_q4_0_vnni(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, float out[4][2]);
dot2x4_q4_fn quant_pick_q4_kernel2x4(void);

/* Two weight rows x ntok (1..6) activation tokens in a single pass over w. */
typedef void (*dot2xN_q4_fn)(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);
void dot2xN_q4_0_ref(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);
void dot2xN_q4_0_avx2(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);
void dot2xN_q4_0_vnni(int nb, const block_q4_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);
dot2xN_q4_fn quant_pick_q4_kernel2xN(void);

/* Repack `out` rows of `nb` Q4_0 blocks into 8-row interleaved unsigned nibbles and scales.
 * `qs_dst` holds ((out + 7) / 8) * nb * 128 bytes; `d_dst` holds ((out + 7) / 8) * nb * 8 uint16_t. */
void repack_q4_0(const block_q4_0 *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst);

/* Repack `out` rows of `nb` Q4_0 blocks into FP16 column-packed layout for Intel Arc DPAS systolic GEMM.
 * `fp16_b_base` is the base of the allocated buffer; row0 is the starting row offset in that buffer.
 * Each 32 columns are grouped contiguously across K/16 slices of 256 uint32s. */
void repack_q4_0_f16(const block_q4_0 *w, int nb, int rows, int row0, uint32_t *fp16_b_base);

/* Eight weight rows at once from 8-row repacked Q4_0 using unsigned nibbles + Q8 sigma correction. */
typedef void (*dot8_q4_fn)(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void dot8_q4_0_ref(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void dot8_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void dot8_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
dot8_q4_fn quant_pick_q4_kernel8(void);

/* Sixteen weight rows (two adjacent 8-row repacked groups) x 1 token for TG decode. */
typedef void (*dot16_q4_fn)(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                            const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void dot16_q4_0_ref(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                    const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void dot16_q4_0_avx2(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                     const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void dot16_q4_0_vnni(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                     const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
dot16_q4_fn quant_pick_q4_kernel16(void);

/* Eight weight rows x four activation tokens at once from 8-row repacked Q4_0 for prefill. */
typedef void (*dot8x4_q4_fn)(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]);
void dot8x4_q4_0_ref(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]);
void dot8x4_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]);
void dot8x4_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, int astride, float out[4][8]);
dot8x4_q4_fn quant_pick_q4_kernel8x4(void);

/* L1 K-tiled pre-unpacked 8-row x ntok GEMM for prefill (bit-identical to dot8_q4_0_ref).
 * Writes `nout` (1..8) elements starting at `r_off` (0..7) into `y[t * ldy + 0..nout-1]`. */
typedef void (*gemm8_q4_fn)(int nb, const uint8_t *wqs, const uint16_t *wd,
                            const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void gemm8_q4_0_ref(int nb, const uint8_t *wqs, const uint16_t *wd,
                    const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void gemm8_q4_0_avx2(int nb, const uint8_t *wqs, const uint16_t *wd,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void gemm8_q4_0_vnni(int nb, const uint8_t *wqs, const uint16_t *wd,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
gemm8_q4_fn quant_pick_q4_gemm8(void);

/* L1 K-tiled pre-unpacked 16-row (two adjacent 8-row groups) x ntok GEMM for prefill. */
typedef void (*gemm16_q4_fn)(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                             const uint8_t *wqs1, const uint16_t *wd1,
                             const block_q8 *a, int astride, int ntok, float *y, int ldy);
void gemm16_q4_0_ref(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                     const uint8_t *wqs1, const uint16_t *wd1,
                     const block_q8 *a, int astride, int ntok, float *y, int ldy);
void gemm16_q4_0_avx2(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1,
                      const block_q8 *a, int astride, int ntok, float *y, int ldy);
void gemm16_q4_0_vnni(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                      const uint8_t *wqs1, const uint16_t *wd1,
                      const block_q8 *a, int astride, int ntok, float *y, int ldy);
gemm16_q4_fn quant_pick_q4_gemm16(void);

/* Q6_K weights x Q8_K activations (one scale per 256 elements + 16-group sums), used by the output head.
 * Integer sums are exact, so the scalar, AVX2, and VNNI kernels agree bit for bit. */
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } block_q8K;
void  quantize_q8K(const float *x, block_q8K *y, int n);
float dot_q6_K_q8K_ref(int nb, const block_q6_K *w, const block_q8K *a);
float dot_q6_K_q8K(int nb, const block_q6_K *w, const block_q8K *a);   /* best available */
void  dot4_q6_K_q8K(int nb, const block_q6_K *w, int stride, const block_q8K *a, float out[4]);

/* float dot, used by the Q6_K head after row dequantization, plus f16/f32 matmul kernels */
float dot_f32(const float *a, const float *b, int n);
void  dot4_f32(int n, const float *w, int stride, const float *x, float out[4]);
float dot_f16_f32(int n, const uint16_t *w, const float *x);
void  dot4_f16_f32(int n, const uint16_t *w, int stride, const float *x, float out[4]);
float dot_q4_0_f32(int nb, const block_q4_0 *w, const float *a);
void  dot4_q4_0_f32(int nb, const block_q4_0 *w, int stride, const float *a, float out[4]);

/* BF16 weights x f32 / Q8 activations (lossless FP32 accumulation) */
float dot_bf16_f32(int n, const uint16_t *w, const float *x);
void  dot4_bf16_f32(int n, const uint16_t *w, int stride, const float *x, float out[4]);
void  dot8_bf16(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void  dot16_bf16(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void  gemm8_bf16(int nb, const uint8_t *wqs, const uint16_t *wd,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void  gemm16_bf16(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy);

/* Q8_0 weights x Q8 / f32 activations (vision encoder + Q8_0 LLM weights) */
void  dequant_row_q8_0(const block_q8_0 *x, float *y, int n);
float dot_q8_0_q8(int nb, const block_q8_0 *w, const block_q8 *a);
void  dot4_q8_0_q8(int nb, const block_q8_0 *w, int stride, const block_q8 *a, float out[4]);
float dot_q8_0_f32(int nb, const block_q8_0 *w, const float *a);
void  dot4_q8_0_f32(int nb, const block_q8_0 *w, int stride, const float *a, float out[4]);
void  repack_q8_0(const block_q8_0 *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst);
void  repack_q8_0_f16(const block_q8_0 *w, int nb, int rows, int row0, uint32_t *fp16_b_base);
void  dot8_q8_0(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void  dot16_q8_0(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void  gemm8_q8_0(int nb, const uint8_t *wqs, const uint16_t *wd,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void  gemm16_q8_0(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy);

/* Q4_1 weights (w = d * q + m): repack into 8-row nibble + (d[8], m[8]) groups & f16 columns */
void  repack_q4_1(const block_q4_1 *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst);
void  repack_q4_1_f16(const block_q4_1 *w, int nb, int rows, int row0, uint32_t *fp16_b_base);
float dot_q4_1_f32(int nb, const block_q4_1 *w, const float *a);
void  dot4_q4_1_f32(int nb, const block_q4_1 *w, int stride, const float *a, float out[4]);
void  dot8_q4_1(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void  dot16_q4_1(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void  gemm8_q4_1(int nb, const uint8_t *wqs, const uint16_t *wd,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void  gemm16_q4_1(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy);

/* Q5_K weights (w = d*sc*q5 - dmin*m): 8-row repack (160B wqs + 10 u16 wd per 32-blk) & f16 columns */
void  repack_q5_K(const block_q5_K *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst);
void  repack_q5_K_f16(const block_q5_K *w, int nb, int rows, int row0, uint32_t *fp16_b_base);
float dot_q5_K_f32(int nb, const block_q5_K *w, const float *a);
void  dot4_q5_K_f32(int nb, const block_q5_K *w, int stride, const float *a, float out[4]);
void  dot8_q5_K(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void  dot16_q5_K(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void  gemm8_q5_K(int nb, const uint8_t *wqs, const uint16_t *wd,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void  gemm16_q5_K(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy);

/* Q6_K weights (w = d*sc*q6): 8-row repack (256B int8 wqs per 32-blk + 72 u16 wd per 256-blk) */
void  repack_q6_K(const block_q6_K *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst);
void  dot8_q6_K(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void  dot16_q6_K(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                 const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void  gemm8_q6_K(int nb, const uint8_t *wqs, const uint16_t *wd,
                 const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void  gemm16_q6_K(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy);

/* IQ4_NL direct-mmap & 8-row repacked weights x f32 / Q8 activations */
float dot_iq4_nl_f32(int nb, const block_iq4_nl *w, const float *a);
void  dot4_iq4_nl_f32(int nb, const block_iq4_nl *w, int stride, const float *a, float out[4]);
float dot_iq4_nl_q8(int nb, const block_iq4_nl *w, const block_q8 *a);
void  dot4_iq4_nl_q8(int nb, const block_iq4_nl *w, int stride, const block_q8 *a, float out[4]);
void  dot2xN_iq4_nl_q8(int nb, const block_iq4_nl *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);
void  dot8_iq4_nl(int nb, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void  dot16_iq4_nl(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                   const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void  gemm8_iq4_nl(int nb, const uint8_t *wqs, const uint16_t *wd,
                   const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void  gemm16_iq4_nl(int nb, const uint8_t *wqs0, const uint16_t *wd0,
                    const uint8_t *wqs1, const uint16_t *wd1,
                    const block_q8 *a, int astride, int ntok, float *y, int ldy);

/* IQ4_XS (256-elem superblocks, nb = in / 32) direct-mmap & 8-row repacked (into IQ4_NL layout) */
void  repack_iq4_xs(const block_iq4_xs *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst);
float dot_iq4_xs_f32(int nb, const block_iq4_xs *w, const float *a);
void  dot4_iq4_xs_f32(int nb, const block_iq4_xs *w, int stride, const float *a, float out[4]);
float dot_iq4_xs_q8(int nb, const block_iq4_xs *w, const block_q8 *a);
void  dot4_iq4_xs_q8(int nb, const block_iq4_xs *w, int stride, const block_q8 *a, float out[4]);
void  dot2xN_iq4_xs_q8(int nb, const block_iq4_xs *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);

/* Q4_K (256-elem superblocks, nb = in / 32) direct-mmap & 8-row repacked (into Q4_1 layout with -m) */
void  repack_q4_K(const block_q4_K *w, int nb, int out, uint8_t *qs_dst, uint16_t *d_dst);
float dot_q4_K_f32(int nb, const block_q4_K *w, const float *a);
void  dot4_q4_K_f32(int nb, const block_q4_K *w, int stride, const float *a, float out[4]);
float dot_q4_K_q8(int nb, const block_q4_K *w, const block_q8 *a);
void  dot4_q4_K_q8(int nb, const block_q4_K *w, int stride, const block_q8 *a, float out[4]);
void  dot2xN_q4_K_q8(int nb, const block_q4_K *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);

/* Raw mmap Q8_0 weights x ntok Q8 activations */
void  dot2xN_q8_0_q8(int nb, const block_q8_0 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);

/* NVFP4 direct-mmap & 8-row repacked kernels (nb64 = in / 64, nb32 = in / 32) */
void  repack_nvfp4(const block_nvfp4 *w, int nb64, int out, uint8_t *qs_dst, uint16_t *d_dst);
float dot_nvfp4_f32(int nb64, const block_nvfp4 *w, const float *a);
void  dot4_nvfp4_f32(int nb64, const block_nvfp4 *w, int stride, const float *a, float out[4]);
float dot_nvfp4_q8(int nb64, const block_nvfp4 *w, const block_q8 *a);
void  dot4_nvfp4_q8(int nb64, const block_nvfp4 *w, int stride, const block_q8 *a, float out[4]);
void  dot2xN_nvfp4_q8(int nb64, const block_nvfp4 *w, int wstride, const block_q8 *a, int astride, int ntok, float out[][2]);
void  dot8_nvfp4(int nb32, const uint8_t *wqs, const uint16_t *wd, const block_q8 *a, float out[8]);
void  dot16_nvfp4(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                  const uint8_t *wqs1, const uint16_t *wd1, const block_q8 *a, float out[16]);
void  gemm8_nvfp4(int nb32, const uint8_t *wqs, const uint16_t *wd,
                  const block_q8 *a, int astride, int ntok, float *y, int ldy, int r_off, int nout);
void  gemm16_nvfp4(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                   const uint8_t *wqs1, const uint16_t *wd1,
                   const block_q8 *a, int astride, int ntok, float *y, int ldy);

typedef struct { const void *w; const uint8_t *qs; const uint16_t *d; const uint32_t *fp16_b; int in, out, type; const int8_t *had_sign; int had_block; } qmat;
typedef struct {
    const void *w; const float *scale;
    uint8_t *rp_qs; uint16_t *rp_d;
    size_t rp_qs_stride, rp_d_stride;
    int in, out, n_exp, type;
    size_t expert_bytes;
} qexps;

#endif
