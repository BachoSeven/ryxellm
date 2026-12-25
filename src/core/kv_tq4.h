/* TurboQuant (TQ4): data-oblivious 4-bit KV cache quantization using
 * deterministic per-(layer, kv_head) Rademacher sign flips, Fast Walsh-Hadamard
 * Transform (FWHT), and 16-level Gaussian Lloyd-Max scalar quantization.
 */
#ifndef XELLM_KV_TQ4_H
#define XELLM_KV_TQ4_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    XELLM_KV_FMT_F32 = 0,
    XELLM_KV_FMT_F16 = 1,
    XELLM_KV_FMT_TQ4 = 2
} xellm_kv_fmt;

#define XELLM_TQ4_HEAD_BYTES(dim) ((size_t)(dim) / 2u + 2u)

extern const float    xellm_tq4_centroids[16];
extern const float    xellm_tq4_bounds[15];
extern const uint16_t xellm_tq4_centroids_f16[16];

/* Returns 1 if dim is supported by TQ4 (power of 2 in [64, 512]). */
static inline int xellm_tq4_dim_supported(int dim) {
    return dim >= 64 && dim <= 512 && (dim & (dim - 1)) == 0;
}

/* Deterministic per-(layer, kv_head) Rademacher sign flip (+1 / -1) in-place. */
void xellm_tq4_apply_signs(float *vec, int layer, int kv_head, int dim);

/* Normalized Fast Walsh-Hadamard Transform: vec <- (1/sqrt(dim)) * H_dim * vec. */
void xellm_tq4_fwht(float *vec, int dim);

/* Transform Q into Hadamard domain (sign flip -> FWHT) in-place. */
void xellm_tq4_transform_q(float *q, int layer, int kv_head, int dim);

/* Transform attention output O from Hadamard domain back to standard domain (FWHT -> sign flip). */
void xellm_tq4_untransform_o(float *out, int layer, int kv_head, int dim);

/* Pack one head-vector src[dim] into dst[dim/2 + 2] (sign flip + FWHT + 4-bit Lloyd-Max + FP16 RMS). */
void xellm_tq4_pack_head(const float *src, void *dst, int layer, int kv_head, int dim);

/* Unpack one TQ4 head-vector directly in the Hadamard domain into dst[dim]. */
void xellm_tq4_unpack_had(const void *src, float *dst, int dim);

/* Unpack one TQ4 head-vector back into standard domain dst[dim] (unpack_had + FWHT + sign flip). */
void xellm_tq4_unpack_head(const void *src, float *dst, int layer, int kv_head, int dim);

/* Dot product of nh (1..4) Hadamard-domain queries against 2 TQ4 keys, scaled by attn_scale. */
void xellm_tq4_dot_k_4q(const float *q0, const float *q1, const float *q2, const float *q3, int nh,
                      const void *k0_tq4, const void *k1_tq4, int dim, float attn_scale,
                      float out0[4], float out1[4]);

/* Dot product of nh (1..4) Hadamard-domain queries against 1 TQ4 key, scaled by attn_scale. */
void xellm_tq4_dot_k_1q(const float *q0, const float *q1, const float *q2, const float *q3, int nh,
                      const void *k_tq4, int dim, float attn_scale, float out[4]);

/* Accumulate weighted Hadamard-domain V vector into acc[dim]: acc += weight * V_had. */
void xellm_tq4_accum_v(const void *v_tq4, float weight, float *acc, int dim);

/* Accumulate weighted Hadamard-domain V vector into nh (1..4) accumulators, unpacking V once. */
void xellm_tq4_accum_v_gqa(const void *v_tq4, const float *weights, float *const *accs, int nh, int dim);

#endif
