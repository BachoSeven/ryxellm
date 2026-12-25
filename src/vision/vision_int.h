#ifndef XELLM_VISION_INT_H
#define XELLM_VISION_INT_H

#include "vision.h"
#include "arena.h"
#include "gguf.h"
#include "gpu.h"
#include "pool.h"
#include "quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    VIS_ARCH_LFM3 = 0,
    VIS_ARCH_QWEN3VL = 1,
    VIS_ARCH_GEMMA4 = 2,
    VIS_ARCH_INKLING2 = 3,
} xellm_vis_arch;

typedef struct {
    const void *w; /* block_q4_0*, block_q8_0*, uint16_t* (F16/BF16), or float* (F32) */
    int in, out, type;
    qmat qm;       /* GPU repacked descriptor (Q4_0/Q8_0 qs/d or FP16 fp16_b in USM) */
} vis_mat;

typedef struct {
    int is_conv;
    const float *ln1, *ln2, *ln1_b, *ln2_b;
    const float *qkv_b, *q_b, *k_b, *v_b, *o_b, *up_b, *down_b;
    const float *ls1, *ls2;
    /* conv2d block */
    vis_mat conv_in, conv_out;
    const float *conv_spatial; /* [3 * 3 * E] (F32, ch-major: c*9 + ky*3 + kx) */
    /* attn block */
    vis_mat wq, wk, wv, wo;
    const float *q_norm, *k_norm;
    /* ffn */
    vis_mat ffn_gate, ffn_up, ffn_down;
} vis_layer;

struct xellm_vision {
    gguf_file gguf;
    int gguf_open;
    pool *pool;
    int patch_size, merge_size, image_size;
    int n_embd, n_ff, n_layer, n_head, n_kv_head, head_dim;
    int proj_dim, min_pixels, max_pixels, max_dim, use_silu;
    float eps, mean[3], std[3];

    float *patch_w; /* [n_embd][3 * patch_size * patch_size] = w0 + w1 */
    const float *embd_norm, *patch_bias, *positions;
    const float *class_embd, *class_pos_embd, *pre_ln_w, *pre_ln_b;
    xellm_vis_arch arch;
    int position_side;
    vis_layer *layers;

    const float *mm_in_norm_w, *mm_in_norm_b;
    vis_mat mm0, mm2;
    const float *mm0_b, *mm2_b;
    /* Gemma-4 unified encoder-free vision (gemma4uv) */
    const float *g4_norm1_w, *g4_norm1_b;
    const float *g4_norm2_w, *g4_norm2_b;
    const float *g4_norm3_w, *g4_norm3_b;
    vis_mat g4_patch_embd, g4_proj;
    int g4_pos_len;
    void (*prog_cb)(void *user, int step, int total);
    void *prog_user;
    const volatile sig_atomic_t *abort_flag;

    /* Optional Intel Level Zero XMX GPU acceleration */
    xellm_gpu *gpu;
    int gpu_force;
    void *gpu_w_buf;   int gpu_w_is_gpu;
    void *gpu_vec_buf; int gpu_vec_is_gpu;
    float *g_x;   int g_x_is_gpu;   size_t g_x_bytes;
    void  *g_ha;  int g_ha_is_gpu;  size_t g_ha_bytes;
    float *g_b0;  int g_b0_is_gpu;  size_t g_b0_bytes;
    float *g_b1;  int g_b1_is_gpu;  size_t g_b1_bytes;
    float *g_b2;  int g_b2_is_gpu;  size_t g_b2_bytes;
    float *g_b3;  int g_b3_is_gpu;  size_t g_b3_bytes;
    float *g_out; int g_out_is_gpu; size_t g_out_bytes;
};

float *xellm_vis_preprocess(const xellm_vision *v, const xellm_image *img, int dw, int dh);
void xellm_vis_patch_embd(const xellm_vision *v, const float *rgb, int dw, int wp, int hp, float *out);
void xellm_vision_gpu_init(xellm_vision *v);
void xellm_vision_gpu_free(xellm_vision *v);
int  xellm_vision_encode_gpu(xellm_vision *v, const float *rgb, int dw, int wp, int hp, int n_vis, float *out);

#endif /* XELLM_VISION_INT_H */
