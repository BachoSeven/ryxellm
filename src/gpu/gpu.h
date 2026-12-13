/* Intel Level Zero XMX GPU backend (zero-copy USM Host-Cached + SPIR-V DPAS). */
#ifndef LFMX_GPU_H
#define LFMX_GPU_H
#include <signal.h>
#include <stddef.h>
#include "model.h"

typedef struct lfm_gpu lfm_gpu;
typedef struct { const qmat *m; float *y; int ld; } mm_task;

/* Default minimum batch size for automatic GPU XMX dispatch in hybrid mode. */
#define LFM_GPU_MIN_N 4

/* Allocate zero-copy USM Host-Cached memory when Level Zero is available; falls back
 * transparently to aligned CPU memory (+ THP for >= 2 MiB). Sets *is_gpu = 1 if USM. */
void *lfm_gpu_alloc_host(size_t size, size_t align, int *is_gpu);
void  lfm_gpu_free_host(void *ptr, int is_gpu);

/* Returns 1 if an Intel Level Zero GPU with XMX DPAS support is initialized. */
int      lfm_gpu_available(void);
lfm_gpu *lfm_gpu_new(void);
void     lfm_gpu_free(lfm_gpu *g);

/* Synchronize host with GPU command list (blocks until pending commands finish). */
int lfm_gpu_sync(lfm_gpu *g);
/* Synchronize host with GPU command list, invoking cb(user, l+1, n_layers) as each layer completes.
 * Polls in 50ms slices so *abort_flag can interrupt immediately (returns -2 on abort, -1 on error). */
int lfm_gpu_sync_cb(lfm_gpu *g, void (*cb)(void *user, int cur_layer, int n_layers), void *user,
                    const volatile sig_atomic_t *abort_flag);

/* Insert an execution & cache barrier into the GPU command list. */
int lfm_gpu_barrier(lfm_gpu *g);
void lfm_gpu_moe_signal(lfm_gpu *g, int slot);
int  lfm_gpu_moe_wait(lfm_gpu *g, int slot);

/* Lightweight per-layer completion events (zero GPU/CPU stall). */
void lfm_gpu_events_reset(lfm_gpu *g, int n);
void lfm_gpu_signal_layer(lfm_gpu *g, int layer);
int  lfm_gpu_completed_layers(lfm_gpu *g, int n);

/* Parse LFMX_GPU environment default: 0 = off, 1 = auto, 2 = force. */
int lfm_gpu_env_mode(void);
int lfm_gpu_min_n(void);

/* Execute 1..4 Q4_0 x Q8_0 matrix multiplications sharing qa[0..n_tok-1] on XMX.
 * Returns 0 on success, non-zero on error. */
int lfm_gpu_mm(lfm_gpu *g, const mm_task *tasks, int n_tasks,
               const block_q8 *qa, int qstride, int n_tok);

/* Asynchronous variant: appends GEMM kernel + barrier without blocking host. */
int lfm_gpu_mm_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const block_q8 *qa, int qstride, int n_tok);

/* Fused Q4_0 gate + up + activation + block_q8 quantization (SiLU=0, GELU_tanh=1) for n_tok >= 32. */
int lfm_gpu_gemm_q4_gate_up_act_async(lfm_gpu *g,
                                      const void *wqs_gate, const void *wd_gate,
                                      const void *wqs_up,   const void *wd_up,
                                      const block_q8 *qa, int qstride,
                                      block_q8 *qa_out, int qstride_out,
                                      int n_tok, int K, int FF, int act_type);

/* Elementwise and activation pipeline kernels on Level Zero: */
int lfm_gpu_rmsnorm_quant(lfm_gpu *g, const float *x, int ldx, const float *w,
                          block_q8 *qa, int qstride, int n_tok, int E, float eps);
/* Head preparation also retains normalized float hidden states for MTP. */
int lfm_gpu_head_norm_quant(lfm_gpu *g, const float *x, int ldx, const float *w,
                            block_q8 *qa, float *hidden, int n_tok, int E, float eps);
int lfm_gpu_gemv_q6_k_q8(lfm_gpu *g, const qmat *m, const block_q8 *qa, float *y);
int lfm_gpu_softcap(lfm_gpu *g, float *logits, int n_tok, int vocab, float softcap);
int lfm_gpu_silu_mul_quant(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                           block_q8 *qa, int qstride, int n_tok, int FF);
int lfm_gpu_act_mul_quant(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                          block_q8 *qa, int qstride, int n_tok, int FF, int act_type);
int lfm_gpu_postnorm_res_scale(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                               const float *w, int n_tok, int E, float eps, float out_scale);
int lfm_gpu_postnorm_res(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                         const float *w, int n_tok, int E, float eps);
int lfm_gpu_fused_add_rmsnorm_q8(lfm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                                 const float *post_w, const float *next_w,
                                 block_q8 *qa, int qstride, int n_tok, int E, float eps, float out_scale);
int lfm_gpu_quant(lfm_gpu *g, const float *src, int ld_src,
                  block_q8 *qa, int qstride, int n_tok, int K);

/* Systolic FP16 DPAS routines for prefill (n_tok >= 64): */
int lfm_gpu_mm_f16(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                   const void *ha, int ld_ha, int n_tok);
int lfm_gpu_mm_f16_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                         const void *ha, int ld_ha, int n_tok);
/* On-the-fly dequantized Quantized-Weight x FP16-Activation XMX DPAS routines (zero fp16_b_buf): */
int lfm_gpu_mm_q_f16(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const void *ha, int ld_ha, int n_tok);
int lfm_gpu_mm_q_f16_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                           const void *ha, int ld_ha, int n_tok);
int lfm_gpu_mm_q_f16_nobarrier_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                                     const void *ha, int ld_ha, int n_tok);
/* 1 when the 2D SLM fused gate+up+act kernels are enabled (LFMX_GPU_GU_2D, default 1). */
int lfm_gpu_gu_2d_enabled(const lfm_gpu *g);
/* Override LFMX_GPU_GU_2D at runtime: 0 = old kernels, 1 = 2D for Q8_0 only, 2 = 2D for Q4_0 too. */
void lfm_gpu_set_gu_2d(lfm_gpu *g, int mode);
int lfm_gpu_mm_q4_f16_gate_up_act_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                        const void *ha, int ld_ha,
                                        void *dst_f16, int ld_dst, int n_tok, int act_type);
/* On-the-fly dequantized Quantized-Weight x F32-Activation (split-FP16 XMX) routines: */
int lfm_gpu_mm_q_f32(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                     const float *fa, int ld_fa, int n_tok);
int lfm_gpu_mm_q_f32_async(lfm_gpu *g, const mm_task *tasks, int n_tasks,
                           const float *fa, int ld_fa, int n_tok);
int lfm_gpu_mm_q4_f32_gate_up_act_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                        const float *fa, int ld_fa,
                                        float *dst_f32, int ld_dst, int n_tok, int act_type);
int lfm_gpu_rmsnorm_f32(lfm_gpu *g, const float *x, int ldx, const float *w,
                        float *dst, int ld_dst, int n_tok, int E, float eps);
int lfm_gpu_fused_add_rmsnorm_scale_f32(lfm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        float *dst, int ld_dst, int n_tok, int E, float eps, float out_scale);
int lfm_gpu_fused_add_rmsnorm_f32(lfm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  float *dst, int ld_dst, int n_tok, int E, float eps);
int lfm_gpu_act_mul_f32(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        float *dst, int ld_dst, int n_tok, int FF, int act_type);
int lfm_gpu_gdn_prep_alpha_beta_f32(lfm_gpu *g, const float *fa, int ld_fa,
                                    const float *alpha_w, const float *beta_w,
                                    const float *ssm_dt, const float *ssm_a,
                                    float *decay_out, float *beta_out,
                                    int n_tok, int E, int H_v);
int lfm_gpu_rmsnorm_f16(lfm_gpu *g, const float *x, int ldx, const float *w,
                        void *dst, int ld_dst, int n_tok, int E, float eps);
int lfm_gpu_fused_add_rmsnorm_scale_f16(lfm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        void *dst, int ld_dst, int n_tok, int E, float eps, float out_scale);
int lfm_gpu_fused_add_rmsnorm_f16(lfm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  void *dst, int ld_dst, int n_tok, int E, float eps);
int lfm_gpu_rmsnorm_f16_had128_q8(lfm_gpu *g, const float *x, int ldx,
                                  const float *w, void *ha, int ld_ha,
                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                  int n_tok, int E, float eps);
int lfm_gpu_fused_add_rmsnorm_scale_f16_had128_q8(lfm_gpu *g, float *x, int ldx,
                                                  const float *res, int ld_res,
                                                  const float *post_w, const float *next_w,
                                                  void *ha, int ld_ha,
                                                  block_q8 *dst_qa, int qstride, const int8_t *sign,
                                                  int n_tok, int E, float eps, float out_scale);
int lfm_gpu_mm_ptq1_0_q8_gate_up_silu_had128_async(lfm_gpu *g, const qmat *gate, const qmat *up,
                                                   const block_q8 *qa, int qstride_in,
                                                   block_q8 *dst_qa, int qstride_out,
                                                   const int8_t *sign, int n_tok, int act_type);
int lfm_gpu_silu_mul_f16(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                         void *dst, int ld_dst, int n_tok, int FF);
int lfm_gpu_act_mul_f16(lfm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        void *dst, int ld_dst, int n_tok, int FF, int act_type);
int lfm_gpu_gemm_gate_up_silu_f16_async(lfm_gpu *g, const void *ha, int ld_ha,
                                       const void *b_gate, const void *b_up,
                                       void *dst, int ld_dst, int n_tok, int K, int FF);
int lfm_gpu_gemm_gate_up_act_f16_async(lfm_gpu *g, const void *ha, int ld_ha,
                                      const void *b_gate, const void *b_up,
                                      void *dst, int ld_dst, int n_tok, int K, int FF, int act_type);
int lfm_gpu_quant_f16(lfm_gpu *g, const float *src, int ld_src,
                      void *dst, int ld_dst, int n_tok, int K);
int lfm_gpu_short_conv(lfm_gpu *g, const float *in, int ld_in, void *out, int ld_out,
                       float *conv_state, const float *conv_w, int n_tok, int E, int K);
int lfm_gpu_short_conv_f32(lfm_gpu *g, const float *in, int ld_in, float *out, int ld_out,
                           float *conv_state, const float *conv_w, int n_tok, int E, int K);
int lfm_gpu_attn_qk_prep_rope(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                              const float *v, int ld_v, const float *q_norm, const float *k_norm,
                              const float *ifreq, void *kc, void *vc,
                              int pos0, int win, int cap_a,
                              int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim);
int lfm_gpu_attn_qk_prep_ex(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                            const float *v, int ld_v, const float *q_norm, const float *k_norm,
                            const float *ifreq, void *kc, void *vc,
                            int pos0, int win, int cap_a,
                            int n_tok, int H, int KV, int D, float eps, int v_norm);
int lfm_gpu_attn_qk_prep(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                         const float *v, int ld_v, const float *q_norm, const float *k_norm,
                         const float *ifreq, void *kc, void *vc,
                         int pos0, int win, int cap_a,
                         int n_tok, int H, int KV, int D, float eps);
int lfm_gpu_attn_flash(lfm_gpu *g, const float *q, int ld_q,
                       const void *kc, const void *vc,
                       const float *gate, int ld_gate,
                       float *out, int ld_out, void *out_f16,
                       int pos0, int win, int cap_a, float scale,
                       int n_tok, int H, int KV, int D);
int lfm_gpu_attn_flash_q8(lfm_gpu *g, const float *q, int ld_q,
                          const void *kc, const void *vc,
                          const float *gate, int ld_gate,
                          float *out, int ld_out, void *out_f16,
                          void *out_q8, int qstride,
                          int pos0, int win, int cap_a, float scale,
                          int n_tok, int H, int KV, int D);
int lfm_gpu_attn_qk_prep_tq4(lfm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                             const float *v, int ld_v, const float *q_norm, const float *k_norm,
                             const float *ifreq, void *kc, void *vc,
                             int pos0, int win, int cap_a,
                             int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim, int layer);
int lfm_gpu_attn_flash_tq4(lfm_gpu *g, const float *q, int ld_q,
                           const void *kc, const void *vc,
                           const float *gate, int ld_gate,
                           float *out, int ld_out, void *out_f16,
                           void *out_q8, int qstride,
                           int pos0, int win, int cap_a, float scale,
                           int n_tok, int H, int KV, int D, int layer);
int lfm_gpu_split_q_gate(lfm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         int n_tok, int H, int D);
int lfm_gpu_gdn_prep_alpha_beta(lfm_gpu *g, const void *ha, int ld_ha,
                                const float *alpha_w, const float *beta_w,
                                const float *ssm_dt, const float *ssm_a,
                                float *decay_out, float *beta_out,
                                int n_tok, int E, int H_v);
int lfm_gpu_gdn_prep_alpha_beta_q8(lfm_gpu *g, const block_q8 *qa, int qstride,
                                   const float *alpha_w, const float *beta_w,
                                   const float *ssm_dt, const float *ssm_a,
                                   float *decay_out, float *beta_out,
                                   int n_tok, int E, int H_v);
int lfm_gpu_gdn_prep_beta_alpha_proj(lfm_gpu *g, const float *ba,
                                     const float *ssm_dt, const float *ssm_a,
                                     float *decay_out, float *beta_out,
                                     int n_tok, int H_v);
int lfm_gpu_gdn_conv_silu(lfm_gpu *g, float *qkv, int ld_qkv,
                          float *conv_state, const float *conv_wt,
                          int n_tok, int C, int K);
int lfm_gpu_gdn_l2_norm_qk(lfm_gpu *g, float *qkv, int ld_qkv,
                           int n_tok, int H_k, int S, float eps, float q_scale);
int lfm_gpu_gdn_recurrence(lfm_gpu *g, const float *q_in, int ld_q,
                           const float *k_in, int ld_k,
                           const float *v_in, int ld_v,
                           const float *decay, const float *beta,
                           float *state, float *out, int ld_out,
                           int n_tok, int H_k, int H_v, int S);
int lfm_gpu_gdn_norm_gate(lfm_gpu *g, const float *o, int ld_o,
                          const float *z, int ld_z, const float *nw,
                          void *ha, int ld_ha, float *out_f32, int ld_f32,
                          block_q8 *qa_out, int qstride,
                          int n_tok, int H_v, int S, float eps);
int lfm_gpu_gdn_norm_gate_ex(lfm_gpu *g, const float *o, int ld_o,
                             const float *z, int ld_z, const float *nw,
                             void *ha, int ld_ha, float *out_f32, int ld_f32,
                             block_q8 *qa_out, int qstride,
                             int n_tok, int H_v, int S, float eps, int use_sigmoid);
int lfm_gpu_gdn_norm_gate_had128_q8(lfm_gpu *g, const float *o, int ld_o,
                                    const float *z, int ld_z, const float *nw,
                                    block_q8 *dst_qa, int qstride, const int8_t *sign,
                                    int n_tok, int H_v, int nk, int rep, float eps);

/* Inkling2 / Inkling2-Loop GPU kernels (async in command list + barrier): */
int lfm_gpu_copy_f32(lfm_gpu *g, float *dst, const float *src, size_t count);
int lfm_gpu_add_f32(lfm_gpu *g, float *dst, const float *a, const float *b, size_t count);
int lfm_gpu_ink_mix(lfm_gpu *g, const float *blocks_base, int n_blocks, const float *cur,
                    const float *query, int n_q, float *out, int n_tok, int E);
int lfm_gpu_ink_control(lfm_gpu *g, const float *cur, const float *msg,
                        const float *w_down, const float *w_gain, const float *w_fgt,
                        float *out, float *gate_tmp, float *gf_tmp,
                        int n_tok, int E, int rank);
int lfm_gpu_ink_convolve(lfm_gpu *g, float *cur, int C, const float *weight, const float *dynamic,
                         int n_heads, float *state, int sconv_stride, int ch_off, int n_tok, int K,
                         float *snaps, size_t snap_stride, size_t snap_layer_off);
int lfm_gpu_ink_clip_tau(lfm_gpu *g, float *cur, int dim, int n_heads, const float *scale,
                         float threshold, int apply_tau, int pos0, float alpha, float inv_floor, int n_tok);
int lfm_gpu_ink_kv_store_f16(lfm_gpu *g, const float *k, float *v, void *kc, void *vc,
                             int pos0, int win, int cap_a, float eps, int n_tok, int KV, int D);
int lfm_gpu_ink_rel_table(lfm_gpu *g, const float *r, const float *rel_bias, const float *sinks,
                          float *table_tmp, int pos0, int n_tok, int H, int n_rel, int n_ext);
int lfm_gpu_ink_attn_flash(lfm_gpu *g, const float *q, int ld_q, const void *kc, const void *vc,
                           const float *table_tmp, int n_ext, const float *sinks,
                           const float *gate, int ld_gate, float *out, int ld_out, void *out_f16,
                           int pos0, int win, int cap_a, float scale,
                           int n_tok, int H, int KV, int D);
int lfm_gpu_ink_situ_f16(lfm_gpu *g, const float *gu, void *dst_f16,
                         const float *pair_scales, int n_pairs, int FF,
                         float beta, float linear_beta);
int lfm_gpu_ink_moe_scatter_add(lfm_gpu *g, float *moe_out, const float *dn_out,
                                const int32_t *tok_batch_slot, const float *weights,
                                int n_tok, int K, int E, int zero_init);
int lfm_gpu_ink_moe_route_top8(lfm_gpu *g, const float *x_norm, const float *gate_w,
                               const float *exp_b, const float *dn_scale,
                               int32_t *moe_ids, float *scaled_weights,
                               int n_tok, int E, int n_exp, int K, float w_scale);
int lfm_gpu_ink_moe_bucket_plan(lfm_gpu *g, const int32_t *moe_ids, const float *gu_scale,
                                int32_t *tok_batch_slot, int32_t *pair_src_tok,
                                float *pair_scales, int32_t *tiles, int32_t *n_tiles_out,
                                int n_pairs, int K, int n_exp, int tile_m);
int lfm_gpu_ink_moe_scatter_in_f16(lfm_gpu *g, const float *x_norm, const int32_t *pair_src_tok,
                                   void *moe_in_f16, int E, int n_pairs);
int lfm_gpu_ink_moe_scatter_in_f16_h(lfm_gpu *g, const void *x_f16, const int32_t *pair_src_tok,
                                     void *moe_in_f16, int E, int n_pairs);
int lfm_gpu_mm_q_f16_grouped(lfm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                             uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                             const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                             int out_rows, int ldy, int in_dim, int tile_m);
int lfm_gpu_mm_q_f16_grouped_async(lfm_gpu *g, int qtype, const void *wqs_base, const void *wd_base,
                                   uint64_t wqs_stride, uint64_t wd_stride, float *y, const void *A,
                                   const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                   int out_rows, int ldy, int in_dim, int tile_m);
int lfm_gpu_mm_iq4_nl_f16_grouped_gu_silu(lfm_gpu *g,
                                          const void *g_wqs, const void *g_wd,
                                          const void *u_wqs, const void *u_wd,
                                          uint64_t wqs_stride, uint64_t wd_stride,
                                          void *h_out, const void *A,
                                          const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                          int out_rows, int ldy, int in_dim, int tile_m);
int lfm_gpu_mm_iq4_nl_f16_grouped_gu_silu_async(lfm_gpu *g,
                                                const void *g_wqs, const void *g_wd,
                                                const void *u_wqs, const void *u_wd,
                                                uint64_t wqs_stride, uint64_t wd_stride,
                                                void *h_out, const void *A,
                                                const int32_t *tiles, const int32_t *n_tiles_ptr, int max_tiles,
                                                int out_rows, int ldy, int in_dim, int tile_m);
int lfm_gpu_gemv_grouped_gu_silu_async(lfm_gpu *g, int qtype,
                                       const void *g_wqs, const void *g_wd,
                                       const void *u_wqs, const void *u_wd,
                                       uint64_t wqs_stride, uint64_t wd_stride,
                                       void *h_out, const void *x_f16,
                                       int out_rows, int ldy, int in_dim, int n_exp_used);
int lfm_gpu_gemv_grouped_down_acc_async(lfm_gpu *g, int qtype,
                                        const void *d_wqs, const void *d_wd,
                                        uint64_t wqs_stride, uint64_t wd_stride,
                                        float *out, const void *h_in, const float *weights,
                                        int out_rows, int ld_in, int in_dim, int n_exp_used);
int lfm_gpu_gemv_q_f16_async(lfm_gpu *g, int qtype,
                             const void *wqs, const void *wd,
                             float *out, const void *x_f16,
                             int out_rows, int in_dim);
int lfm_gpu_gemv_q8_0_f16_gu_silu_async(lfm_gpu *g,
                                        const void *g_wqs, const void *g_wd,
                                        const void *u_wqs, const void *u_wd,
                                        void *h_out, const void *x_f16,
                                        int out_rows, int in_dim);
int lfm_gpu_hadamard_f16(lfm_gpu *g, const void *src, int ld_src, void *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok);
int lfm_gpu_hadamard_f16_q8(lfm_gpu *g, const void *src, int ld_src,
                            block_q8 *dst_qa, int qstride,
                            const int8_t *sign, int width, int block_size,
                            int nk, int rep, int hd, int n_tok);
int lfm_gpu_hadamard_f32(lfm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         const int8_t *sign, int width, int block_size,
                         int nk, int rep, int hd, int n_tok);

/* Qwen4exp Hyper-Connections & Shared Expert async kernels: */
int lfm_gpu_q4_hc_norm_f16(lfm_gpu *g, const float *res_hc, const float *w_norm,
                           float *xn, void *ha, int n_tok, int E, int hc, float eps);
int lfm_gpu_q4_hc_silu_split_f16(lfm_gpu *g, const float *lo_ij, int ld_lo,
                                 void *ha, float *inject_out,
                                 int n_tok, int lr, int hc, float inv_hc);
int lfm_gpu_q4_hc_mix_out(lfm_gpu *g, const float *xn, const float *gate,
                          float *mixed_out, void *ha_out,
                          int n_tok, int E, int hc, float inv_hc);
int lfm_gpu_q4_hc_combine(lfm_gpu *g, float *res_hc, const float *block_out,
                          const float *inject, int n_tok, int E, int hc);
int lfm_gpu_q4_shexp_gate_add(lfm_gpu *g, float *out, const float *cur,
                              const float *gate_inp, const float *sh_out,
                              int n_tok, int E);
int lfm_gpu_q4_qsa_update_kpool(lfm_gpu *g, const float *idx_k,
                                float *k_raw, float *k_pool,
                                const float *w_norm, const float *inv_freq,
                                int pos0, int n_tok, int KP, int ID, int r_dim, float eps);

/* Vision encoder GPU kernels (async in command list + barrier): */
int lfm_gpu_vis_layernorm_f16(lfm_gpu *g, const float *x, const float *w, const float *b,
                              void *dst_f16, int n_tok, int E, float eps);
int lfm_gpu_vis_bias_gelu_f16(lfm_gpu *g, const float *src, const float *bias,
                              void *dst_f16, int n_tok, int D, int use_erf);
int lfm_gpu_vis_bias_add_res(lfm_gpu *g, float *x, const float *src, const float *bias,
                             int n_tok, int E);
int lfm_gpu_vis_add_bias_f32(lfm_gpu *g, float *dst, const float *bias, int n_tok, int D);
int lfm_gpu_vis_qkv_prep_rope(lfm_gpu *g, const float *qkv_in, const float *qkv_b,
                              float *q, float *k, float *v,
                              const float *q_norm, const float *k_norm,
                              int np, int wp, int H, int KV, int D, float eps, int is_fused);
int lfm_gpu_vis_attn_bidir_f16(lfm_gpu *g, const float *q, const float *k, const float *v,
                               void *out_f16, int np, int H, int KV, int D, float scale);
int lfm_gpu_vis_conv2d_spatial_f16(lfm_gpu *g, const float *in, const float *w,
                                   void *out_f16, int hp, int wp, int E);
int lfm_gpu_vis_merge_norm_f16(lfm_gpu *g, const float *x, const float *norm_w, const float *norm_b,
                               void *out_f16, int hp, int wp, int E, int ms, float eps);

#endif
