/* Intel Level Zero XMX GPU backend (zero-copy USM Host-Cached + SPIR-V DPAS). */
#ifndef XELLM_GPU_H
#define XELLM_GPU_H
#include <signal.h>
#include <stddef.h>
#include "quant.h"

typedef struct xellm_gpu xellm_gpu;
typedef struct { const qmat *m; float *y; int ld; } mm_task;

/* Default minimum batch size for automatic GPU XMX dispatch in hybrid mode. */
#define XELLM_GPU_MIN_N 4

/* Allocate zero-copy USM Host-Cached memory when Level Zero is available; falls back
 * transparently to aligned CPU memory (+ THP for >= 2 MiB). Sets *is_gpu = 1 if USM. */
void *xellm_gpu_alloc_host(size_t size, size_t align, int *is_gpu);
void  xellm_gpu_free_host(void *ptr, int is_gpu);

/* Returns 1 if an Intel Level Zero GPU with XMX DPAS support is initialized. */
int      xellm_gpu_available(void);
xellm_gpu *xellm_gpu_new(void);
void     xellm_gpu_free(xellm_gpu *g);

/* Synchronize host with GPU command list (blocks until pending commands finish). */
int xellm_gpu_sync(xellm_gpu *g);
/* Synchronize host with GPU command list, invoking cb(user, l+1, n_layers) as each layer completes.
 * Polls in 50ms slices so *abort_flag can interrupt immediately (returns -2 on abort, -1 on error). */
int xellm_gpu_sync_cb(xellm_gpu *g, void (*cb)(void *user, int cur_layer, int n_layers), void *user,
                    const volatile sig_atomic_t *abort_flag);

/* Insert an execution & cache barrier into the GPU command list. */
int xellm_gpu_barrier(xellm_gpu *g);
void xellm_gpu_moe_signal(xellm_gpu *g, int slot);
int  xellm_gpu_moe_wait(xellm_gpu *g, int slot);

/* Lightweight per-layer completion events (zero GPU/CPU stall). */
void xellm_gpu_events_reset(xellm_gpu *g, int n);
void xellm_gpu_signal_layer(xellm_gpu *g, int layer);
int  xellm_gpu_completed_layers(xellm_gpu *g, int n);

/* Parse XELLM_GPU environment default: 0 = off, 1 = auto, 2 = force. */
int xellm_gpu_env_mode(void);
int xellm_gpu_min_n(void);

/* Execute 1..4 Q4_0 x Q8_0 matrix multiplications sharing qa[0..n_tok-1] on XMX.
 * Returns 0 on success, non-zero on error. */
int xellm_gpu_mm(xellm_gpu *g, const mm_task *tasks, int n_tasks,
               const block_q8 *qa, int qstride, int n_tok);

/* Asynchronous variant: appends GEMM kernel + barrier without blocking host. */
int xellm_gpu_mm_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                     const block_q8 *qa, int qstride, int n_tok);

/* Fused Q4_0 gate + up + activation + block_q8 quantization (SiLU=0, GELU_tanh=1) for n_tok >= 32. */
int xellm_gpu_gemm_q4_gate_up_act_async(xellm_gpu *g,
                                      const void *wqs_gate, const void *wd_gate,
                                      const void *wqs_up,   const void *wd_up,
                                      const block_q8 *qa, int qstride,
                                      block_q8 *qa_out, int qstride_out,
                                      int n_tok, int K, int FF, int act_type);

/* Elementwise and activation pipeline kernels on Level Zero: */
int xellm_gpu_rmsnorm_quant(xellm_gpu *g, const float *x, int ldx, const float *w,
                          block_q8 *qa, int qstride, int n_tok, int E, float eps);
/* Head preparation also retains normalized float hidden states for MTP. */
int xellm_gpu_head_norm_quant(xellm_gpu *g, const float *x, int ldx, const float *w,
                            block_q8 *qa, float *hidden, int n_tok, int E, float eps);
int xellm_gpu_gemv_q6_k_q8(xellm_gpu *g, const qmat *m, const block_q8 *qa, float *y);
int xellm_gpu_softcap(xellm_gpu *g, float *logits, int n_tok, int vocab, float softcap);
int xellm_gpu_silu_mul_quant(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                           block_q8 *qa, int qstride, int n_tok, int FF);
int xellm_gpu_act_mul_quant(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                          block_q8 *qa, int qstride, int n_tok, int FF, int act_type);
int xellm_gpu_postnorm_res_scale(xellm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                               const float *w, int n_tok, int E, float eps, float out_scale);
int xellm_gpu_postnorm_res(xellm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                         const float *w, int n_tok, int E, float eps);
int xellm_gpu_fused_add_rmsnorm_q8(xellm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                                 const float *post_w, const float *next_w,
                                 block_q8 *qa, int qstride, int n_tok, int E, float eps, float out_scale);
int xellm_gpu_quant(xellm_gpu *g, const float *src, int ld_src,
                  block_q8 *qa, int qstride, int n_tok, int K);

/* Systolic FP16 DPAS routines for prefill (n_tok >= 64): */
int xellm_gpu_mm_f16(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                   const void *ha, int ld_ha, int n_tok);
int xellm_gpu_mm_f16_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                         const void *ha, int ld_ha, int n_tok);
/* On-the-fly dequantized Quantized-Weight x FP16-Activation XMX DPAS routines (zero fp16_b_buf): */
int xellm_gpu_mm_q_f16(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                     const void *ha, int ld_ha, int n_tok);
int xellm_gpu_mm_q_f16_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                           const void *ha, int ld_ha, int n_tok);
int xellm_gpu_mm_q_f16_nobarrier_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                                     const void *ha, int ld_ha, int n_tok);
/* 1 when the 2D SLM fused gate+up+act kernels are enabled (XELLM_GPU_GU_2D, default 1). */
int xellm_gpu_gu_2d_enabled(const xellm_gpu *g);
/* Override XELLM_GPU_GU_2D at runtime: 0 = old kernels, 1 = 2D for Q8_0 only, 2 = 2D for Q4_0 too. */
void xellm_gpu_set_gu_2d(xellm_gpu *g, int mode);
int xellm_gpu_mm_q4_f16_gate_up_act_async(xellm_gpu *g, const qmat *gate, const qmat *up,
                                        const void *ha, int ld_ha,
                                        void *dst_f16, int ld_dst, int n_tok, int act_type);
/* On-the-fly dequantized Quantized-Weight x F32-Activation (split-FP16 XMX) routines: */
int xellm_gpu_mm_q_f32(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                     const float *fa, int ld_fa, int n_tok);
int xellm_gpu_mm_q_f32_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                           const float *fa, int ld_fa, int n_tok);
int xellm_gpu_mm_q4_f32_gate_up_act_async(xellm_gpu *g, const qmat *gate, const qmat *up,
                                        const float *fa, int ld_fa,
                                        float *dst_f32, int ld_dst, int n_tok, int act_type);
int xellm_gpu_rmsnorm_f32(xellm_gpu *g, const float *x, int ldx, const float *w,
                        float *dst, int ld_dst, int n_tok, int E, float eps);
int xellm_gpu_fused_add_rmsnorm_scale_f32(xellm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        float *dst, int ld_dst, int n_tok, int E, float eps, float out_scale);
int xellm_gpu_fused_add_rmsnorm_f32(xellm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  float *dst, int ld_dst, int n_tok, int E, float eps);
int xellm_gpu_act_mul_f32(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        float *dst, int ld_dst, int n_tok, int FF, int act_type);
int xellm_gpu_gdn_prep_alpha_beta_f32(xellm_gpu *g, const float *fa, int ld_fa,
                                    const float *alpha_w, const float *beta_w,
                                    const float *ssm_dt, const float *ssm_a,
                                    float *decay_out, float *beta_out,
                                    int n_tok, int E, int H_v);
int xellm_gpu_rmsnorm_f16(xellm_gpu *g, const float *x, int ldx, const float *w,
                        void *dst, int ld_dst, int n_tok, int E, float eps);
int xellm_gpu_fused_add_rmsnorm_scale_f16(xellm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        void *dst, int ld_dst, int n_tok, int E, float eps, float out_scale);
int xellm_gpu_fused_add_rmsnorm_f16(xellm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  void *dst, int ld_dst, int n_tok, int E, float eps);
int xellm_gpu_rmsnorm_f16_had128_q8(xellm_gpu *g, const float *x, int ldx,
                                  const float *w, void *ha, int ld_ha,
                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                  int n_tok, int E, float eps);
int xellm_gpu_rmsnorm_f16_had1024_q8(xellm_gpu *g, const float *x, int ldx,
                                   const float *w, void *ha, int ld_ha,
                                   block_q8 *dst_qa, int qstride, const int8_t *sign,
                                   int n_tok, int E, float eps);
int xellm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(xellm_gpu *g, float *x, int ldx,
                                                  const float *res, int ld_res,
                                                  const float *post_w, const float *next_w,
                                                  void *ha, int ld_ha,
                                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                                  int n_tok, int E, float eps, float out_scale);
int xellm_gpu_fused_add_rmsnorm_scale_f16_had1024_q8(xellm_gpu *g, float *x, int ldx,
                                                   const float *res, int ld_res,
                                                   const float *post_w, const float *next_w,
                                                   void *ha, int ld_ha,
                                                   block_q8 *dst_qa, int qstride, const int8_t *sign,
                                                   int n_tok, int E, float eps, float out_scale);
int xellm_gpu_mm_ptq1_0_q8_gate_up_silu_had128_async(xellm_gpu *g, const qmat *gate, const qmat *up,
                                                   const block_q8 *qa, int qstride_in,
                                                   block_q8 *dst_qa, int qstride_out,
                                                   const int8_t *sign, int n_tok, int act_type);
int xellm_gpu_mm_ptq1_0_q8_gate_up_silu_f16_async(xellm_gpu *g, const qmat *gate, const qmat *up,
                                                const block_q8 *qa, int qstride_in,
                                                void *dst_ha, int ld_out,
                                                const int8_t *sign, int n_tok, int act_type);
int xellm_gpu_ptq1_0_ngen_ok(const xellm_gpu *g, int n_tok);
int xellm_gpu_silu_mul_f16(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                         void *dst, int ld_dst, int n_tok, int FF);
int xellm_gpu_act_mul_f16(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        void *dst, int ld_dst, int n_tok, int FF, int act_type);
int xellm_gpu_gemm_gate_up_silu_f16_async(xellm_gpu *g, const void *ha, int ld_ha,
                                       const void *b_gate, const void *b_up,
                                       void *dst, int ld_dst, int n_tok, int K, int FF);
int xellm_gpu_gemm_gate_up_act_f16_async(xellm_gpu *g, const void *ha, int ld_ha,
                                      const void *b_gate, const void *b_up,
                                      void *dst, int ld_dst, int n_tok, int K, int FF, int act_type);
int xellm_gpu_quant_f16(xellm_gpu *g, const float *src, int ld_src,
                      void *dst, int ld_dst, int n_tok, int K);
int xellm_gpu_short_conv(xellm_gpu *g, const float *in, int ld_in, void *out, int ld_out,
                       float *conv_state, const float *conv_w, int n_tok, int E, int K);
int xellm_gpu_short_conv_f32(xellm_gpu *g, const float *in, int ld_in, float *out, int ld_out,
                           float *conv_state, const float *conv_w, int n_tok, int E, int K);
int xellm_gpu_attn_qk_prep_rope(xellm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                              const float *v, int ld_v, const float *q_norm, const float *k_norm,
                              const float *ifreq, void *kc, void *vc,
                              int pos0, int win, int cap_a,
                              int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim);
int xellm_gpu_attn_qk_prep_ex(xellm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                            const float *v, int ld_v, const float *q_norm, const float *k_norm,
                            const float *ifreq, void *kc, void *vc,
                            int pos0, int win, int cap_a,
                            int n_tok, int H, int KV, int D, float eps, int v_norm);
int xellm_gpu_attn_qk_prep(xellm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                         const float *v, int ld_v, const float *q_norm, const float *k_norm,
                         const float *ifreq, void *kc, void *vc,
                         int pos0, int win, int cap_a,
                         int n_tok, int H, int KV, int D, float eps);
int xellm_gpu_attn_flash(xellm_gpu *g, const float *q, int ld_q,
                       const void *kc, const void *vc,
                       const float *gate, int ld_gate,
                       float *out, int ld_out, void *out_f16,
                       int pos0, int win, int cap_a, float scale,
                       int n_tok, int H, int KV, int D);
int xellm_gpu_attn_flash_q8(xellm_gpu *g, const float *q, int ld_q,
                          const void *kc, const void *vc,
                          const float *gate, int ld_gate,
                          float *out, int ld_out, void *out_f16,
                          void *out_q8, int qstride,
                          int pos0, int win, int cap_a, float scale,
                          int n_tok, int H, int KV, int D);
int xellm_gpu_attn_qk_prep_tq4(xellm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                             const float *v, int ld_v, const float *q_norm, const float *k_norm,
                             const float *ifreq, void *kc, void *vc,
                             int pos0, int win, int cap_a,
                             int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim, int layer);
int xellm_gpu_attn_flash_tq4(xellm_gpu *g, const float *q, int ld_q,
                           const void *kc, const void *vc,
                           const float *gate, int ld_gate,
                           float *out, int ld_out, void *out_f16,
                           void *out_q8, int qstride,
                           int pos0, int win, int cap_a, float scale,
                           int n_tok, int H, int KV, int D, int layer);
int xellm_gpu_split_q_gate(xellm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         int n_tok, int H, int D);
int xellm_gpu_gdn_prep_alpha_beta(xellm_gpu *g, const void *ha, int ld_ha,
                                const float *alpha_w, const float *beta_w,
                                const float *ssm_dt, const float *ssm_a,
                                float *decay_out, float *beta_out,
                                int n_tok, int E, int H_v);
int xellm_gpu_gdn_prep_alpha_beta_q8(xellm_gpu *g, const block_q8 *qa, int qstride,
                                   const float *alpha_w, const float *beta_w,
                                   const float *ssm_dt, const float *ssm_a,
                                   float *decay_out, float *beta_out,
                                   int n_tok, int E, int H_v);
int xellm_gpu_gdn_prep_beta_alpha_proj(xellm_gpu *g, const float *ba,
                                     const float *ssm_dt, const float *ssm_a,
                                     float *decay_out, float *beta_out,
                                     int n_tok, int H_v);
int xellm_gpu_gdn_conv_silu(xellm_gpu *g, float *qkv, int ld_qkv,
                          float *conv_state, const float *conv_wt,
                          int n_tok, int C, int K);
int xellm_gpu_gdn_l2_norm_qk(xellm_gpu *g, float *qkv, int ld_qkv,
                           int n_tok, int H_k, int S, float eps, float q_scale);
int xellm_gpu_gdn_recurrence(xellm_gpu *g, const float *q_in, int ld_q,
                           const float *k_in, int ld_k,
                           const float *v_in, int ld_v,
                           const float *decay, const float *beta,
                           float *state, float *out, int ld_out,
                           int n_tok, int H_k, int H_v, int S);
int xellm_gpu_gdn_norm_gate(xellm_gpu *g, const float *o, int ld_o,
                          const float *z, int ld_z, const float *nw,
                          void *ha, int ld_ha, float *out_f32, int ld_f32,
                          block_q8 *qa_out, int qstride,
                          int n_tok, int H_v, int S, float eps);
int xellm_gpu_gdn_norm_gate_ex(xellm_gpu *g, const float *o, int ld_o,
                             const float *z, int ld_z, const float *nw,
                             void *ha, int ld_ha, float *out_f32, int ld_f32,
                             block_q8 *qa_out, int qstride,
                             int n_tok, int H_v, int S, float eps, int use_sigmoid);
int xellm_gpu_gdn_norm_gate_had128_q8(xellm_gpu *g, const float *o, int ld_o,
                                    const float *z, int ld_z, const float *nw,
                                    block_q8 *dst_qa, int qstride, const int8_t *sign,
                                    int n_tok, int H_v, int nk, int rep, float eps);
int xellm_gpu_gdn_norm_gate_had1024_q8(xellm_gpu *g, const float *o, int ld_o,
                                     const float *z, int ld_z, const float *nw,
                                     block_q8 *dst_qa, int qstride, const int8_t *sign,
                                     int n_tok, int H_v, int nk, int rep, float eps);

/* Inkling2 / Inkling2-Loop GPU kernels (async in command list + barrier): */
int xellm_gpu_copy_f32(xellm_gpu *g, float *dst, const float *src, size_t count);
int xellm_gpu_add_f32(xellm_gpu *g, float *dst, const float *a, const float *b, size_t count);
int xellm_gpu_ink_mix(xellm_gpu *g, const float *blocks_base, int n_blocks, const float *cur,
                    const float *query, int n_q, float *out, int n_tok, int E);
int xellm_gpu_ink_control(xellm_gpu *g, const float *cur, const float *msg,
                        const float *w_down, const float *w_gain, const float *w_fgt,
                        float *out, float *gate_tmp, float *gf_tmp,
                        int n_tok, int E, int rank);
int xellm_gpu_ink_convolve(xellm_gpu *g, float *cur, int C, const float *weight, const float *dynamic,
                         int n_heads, float *state, int sconv_stride, int ch_off, int n_tok, int K,
                         float *snaps, size_t snap_stride, size_t snap_layer_off);
int xellm_gpu_ink_clip_tau(xellm_gpu *g, float *cur, int dim, int n_heads, const float *scale,
                         float threshold, int apply_tau, int pos0, float alpha, float inv_floor, int n_tok);
int xellm_gpu_ink_kv_store_f16(xellm_gpu *g, const float *k, float *v, void *kc, void *vc,
                             int pos0, int win, int cap_a, float eps, int n_tok, int KV, int D);
int xellm_gpu_ink_rel_table(xellm_gpu *g, const float *r, const float *rel_bias, const float *sinks,
                          float *table_tmp, int pos0, int n_tok, int H, int n_rel, int n_ext);
int xellm_gpu_ink_attn_flash(xellm_gpu *g, const float *q, int ld_q, const void *kc, const void *vc,
                           const float *table_tmp, int n_ext, const float *sinks,
                           const float *gate, int ld_gate, float *out, int ld_out, void *out_f16,
                           int pos0, int win, int cap_a, float scale,
                           int n_tok, int H, int KV, int D);
int xellm_gpu_ink_situ_f16(xellm_gpu *g, const float *gu, void *dst_f16,
                         const float *pair_scales, int n_pairs, int FF,
                         float beta, float linear_beta);
int xellm_gpu_ink_moe_scatter_add(xellm_gpu *g, float *moe_out, const float *dn_out,
                                const int32_t *tok_batch_slot, const float *weights,
                                int n_tok, int K, int E, int zero_init);
int xellm_gpu_ink_moe_route_top8(xellm_gpu *g, const float *x_norm, const float *gate_w,
                               const float *exp_b, const float *dn_scale,
                               int32_t *moe_ids, float *scaled_weights,
                               int n_tok, int E, int n_exp, int K, float w_scale);
int xellm_gpu_ink_moe_bucket_plan(xellm_gpu *g, const int32_t *moe_ids, const float *gu_scale,
                                int32_t *tok_batch_slot, int32_t *pair_src_tok,
                                float *pair_scales, int32_t *tiles, int32_t *n_tiles_out,
                                int n_pairs, int K, int n_exp, int tile_m);
int xellm_gpu_ink_moe_scatter_in_f16(xellm_gpu *g, const float *x_norm, const int32_t *pair_src_tok,
                                   void *moe_in_f16, int E, int n_pairs);
int xellm_gpu_ink_moe_scatter_in_f16_h(xellm_gpu *g, const void *x_f16, const int32_t *pair_src_tok,
                                     void *moe_in_f16, int E, int n_pairs);
int xellm_gpu_mm_q_f16_grouped(xellm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                             uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                             const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                             int out_rows, int ldy, int in_dim, int tile_m);
int xellm_gpu_mm_q_f16_grouped_async(xellm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                                   uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                                   const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                   int out_rows, int ldy, int in_dim, int tile_m);
int xellm_gpu_mm_iq4_nl_f16_grouped_gu_silu(xellm_gpu *g,
                                          const void *g_wqs, const void *g_wd,
                                          const void *u_wqs, const void *u_wd,
                                          uint64_t wqs_stride, uint64_t wd_stride,
                                          void *h_out, const void *A,
                                          const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                          int out_rows, int ldy, int in_dim, int tile_m);
int xellm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(xellm_gpu *g,
                                                const void *g_wqs, const void *g_wd,
                                                const void *u_wqs, const void *u_wd,
                                                uint64_t wqs_stride, uint64_t wd_stride,
                                                void *h_out, const void *A,
                                                const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                                int out_rows, int ldy, int in_dim, int tile_m);
int xellm_gpu_mm_iq4_nl_f16_grouped_gu_situ(xellm_gpu *g,
                                          const void *g_wqs, const void *g_wd,
                                          const void *u_wqs, const void *u_wd,
                                          uint64_t wqs_stride, uint64_t wd_stride,
                                          void *h_out, const void *A,
                                          const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                          int out_rows, int ldy, int in_dim, int tile_m,
                                          const float *pair_scales, float beta, float linear_beta);
int xellm_gpu_gemv_grouped_gu_silu_async(xellm_gpu *g, int qtype,
                                       const void *g_wqs, const void *g_wd,
                                       const void *u_wqs, const void *u_wd,
                                       uint64_t wqs_stride, uint64_t wd_stride,
                                       void *h_out, const void *x_f16,
                                       int out_rows, int ldy, int in_dim, int n_exp_used);
int xellm_gpu_gemv_grouped_down_acc_async(xellm_gpu *g, int qtype,
                                        const void *d_wqs, const void *d_wd,
                                        uint64_t wqs_stride, uint64_t wd_stride,
                                        float *out, const void *h_in, const float *weights,
                                        int out_rows, int ld_in, int in_dim, int n_exp_used);
int xellm_gpu_gemv_q_f16_async(xellm_gpu *g, int qtype,
                             const void *wqs, const void *wd,
                             float *out, const void *x_f16,
                             int out_rows, int in_dim);
int xellm_gpu_gemv_q8_0_f16_gu_silu_async(xellm_gpu *g,
                                        const void *g_wqs, const void *g_wd,
                                        const void *u_wqs, const void *u_wd,
                                        void *h_out, const void *x_f16,
                                        int out_rows, int in_dim);
int xellm_gpu_hadamard_f16(xellm_gpu *g, const void *src, int ld_src, void *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok);
int xellm_gpu_hadamard_f16_q8(xellm_gpu *g, const void *src, int ld_src,
                            block_q8 *dst_qa, int qstride,
                            const int8_t *sign, int width, int block_size,
                            int nk, int rep, int hd, int n_tok);
int xellm_gpu_hadamard_f32(xellm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok);

/* Qwen4exp Hyper-Connections & Shared Expert async kernels: */
int xellm_gpu_q4_hc_norm_f16(xellm_gpu *g, const float *res_hc, const float *w_norm,
                           float *xn, void *ha, int n_tok, int E, int hc, float eps);
int xellm_gpu_q4_hc_silu_split_f16(xellm_gpu *g, const float *lo_ij, int ld_lo,
                                 void *ha, float *inject_out,
                                 int n_tok, int lr, int hc, float inv_hc);
int xellm_gpu_q4_hc_mix_out(xellm_gpu *g, const float *xn, const float *gate,
                          float *mixed_out, void *ha_out,
                          int n_tok, int E, int hc, float inv_hc);
int xellm_gpu_q4_hc_combine(xellm_gpu *g, float *res_hc, const float *block_out,
                          const float *inject, int n_tok, int E, int hc);
int xellm_gpu_q4_shexp_gate_add(xellm_gpu *g, float *out, const float *cur,
                              const float *gate_inp, const float *sh_out,
                              int n_tok, int E);
int xellm_gpu_q4_qsa_update_kpool(xellm_gpu *g, const float *idx_k,
                                float *k_raw, float *k_pool,
                                const float *w_norm, const float *inv_freq,
                                int pos0, int n_tok, int KP, int ID, int r_dim, float eps);

/* Vision encoder GPU kernels (async in command list + barrier): */
int xellm_gpu_vis_layernorm_f16(xellm_gpu *g, const float *x, const float *w, const float *b,
                              void *dst_f16, int n_tok, int E, float eps);
int xellm_gpu_vis_bias_gelu_f16(xellm_gpu *g, const float *src, const float *bias,
                              void *dst_f16, int n_tok, int D, int use_erf);
int xellm_gpu_vis_bias_add_res(xellm_gpu *g, float *x, const float *src, const float *bias,
                             int n_tok, int E);
int xellm_gpu_vis_bias_ls_add_res(xellm_gpu *g, float *x, const float *src, const float *bias,
                                  const float *ls, int n_tok, int E);
int xellm_gpu_vis_add_bias_f32(xellm_gpu *g, float *dst, const float *bias, int n_tok, int D);
int xellm_gpu_vis_qkv_prep_rope(xellm_gpu *g, const float *qkv_in, const float *qkv_b,
                              float *q, float *k, float *v,
                              const float *q_norm, const float *k_norm,
                              int np, int wp, int H, int KV, int D, float eps, int is_fused);
int xellm_gpu_vis_attn_bidir_f16(xellm_gpu *g, const float *q, const float *k, const float *v,
                               void *out_f16, int np, int H, int KV, int D, float scale);
int xellm_gpu_vis_conv2d_spatial_f16(xellm_gpu *g, const float *in, const float *w,
                                   void *out_f16, int hp, int wp, int E);
int xellm_gpu_vis_merge_norm_f16(xellm_gpu *g, const float *x, const float *norm_w, const float *norm_b,
                               void *out_f16, int hp, int wp, int E, int ms, float eps);

#endif
