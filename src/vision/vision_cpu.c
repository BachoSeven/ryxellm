#include "vision_int.h"

/* ---------- Parallel Vision Operators ---------- */

static void vis_rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * sc * w[i];
}

static void vis_layernorm(const float *x, const float *w, const float *b, float *y, int n, float eps) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += x[i];
    float mean = sum / (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    float sc = 1.0f / sqrtf(var / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * sc * w[i] + b[i];
}

typedef struct {
    const xellm_vision *vision;
    const float *rgb;
    int disp_w, grid_w, grid_h;
    float *out;
} vis_patch_job;

static void patch_embd_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_patch_job *j = c;
    const xellm_vision *v = j->vision;
    const int ps = v->patch_size, E = v->n_embd, pdim = 3 * ps * ps;
    const int np = j->grid_w * j->grid_h;
    const int is_ink = (v->arch == VIS_ARCH_INKLING2);
    float patch[3 * 32 * 32]; /* ps <= 32 */
    int lo, hi;
    while (pool_next(v->pool, np, 1, &lo, &hi)) {
        for (int p = lo; p < hi; p++) {
            int pr = p / j->grid_w, pc = p % j->grid_w;
            int y0 = pr * ps, x0 = pc * ps;
            for (int ch = 0; ch < 3; ch++) {
                for (int py = 0; py < ps; py++) {
                    const float *row = j->rgb + ((size_t)(y0 + py) * j->disp_w + x0) * 3;
                    for (int px = 0; px < ps; px++) {
                        patch[(ch * ps + py) * ps + px] = row[px * 3 + ch];
                    }
                }
            }
            float *dst = j->out + (size_t)(p + (is_ink ? 1 : 0)) * E;
            for (int oc = 0; oc < E; oc++)
                dst[oc] = dot_f32(v->patch_w + (size_t)oc * pdim, patch, pdim);
            if (v->arch == VIS_ARCH_QWEN3VL || is_ink) {
                const int side = v->position_side;
                const float y = j->grid_h > 1 ? (float)pr * (side - 1) / (j->grid_h - 1) : 0;
                const float x = j->grid_w > 1 ? (float)pc * (side - 1) / (j->grid_w - 1) : 0;
                const int iy = (int)y, ix = (int)x;
                const int jy = iy + (iy + 1 < side), jx = ix + (ix + 1 < side);
                const float fy = y - iy, fx = x - ix;
                const float *top = v->positions + (size_t)iy * side * E;
                const float *bottom = v->positions + (size_t)jy * side * E;
                const float *bias = v->patch_bias;
                for (int d = 0; d < E; d++) {
                    const float a = top[(size_t)ix * E + d] * (1 - fx) + top[(size_t)jx * E + d] * fx;
                    const float b = bottom[(size_t)ix * E + d] * (1 - fx) + bottom[(size_t)jx * E + d] * fx;
                    dst[d] += (bias ? bias[d] : 0.0f) + a * (1 - fy) + b * fy;
                }
                if (is_ink)
                    vis_layernorm(dst, v->pre_ln_w, v->pre_ln_b, dst, E, v->eps);
            } else {
                vis_rmsnorm(dst, v->embd_norm, dst, E, v->eps);
            }
        }
    }
}

typedef struct {
    const vis_mat *mat;
    const float *bias;
    const block_q8 *act_q8;
    int n_tok, n_blocks;
    float *out;
    pool *pool;
} vis_q8_mm_job;

static void q8_mm_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_q8_mm_job *j = c;
    const int total = j->n_tok * j->mat->out;
    const int out_dim = j->mat->out, nb = j->n_blocks;
    const block_q8_0 *w = (const block_q8_0 *)j->mat->w;
    int lo, hi;
    while (pool_next_guided(j->pool, total, 256, 16, &lo, &hi)) {
        for (int idx = lo; idx < hi;) {
            int t = idx / out_dim, r = idx % out_dim;
            int avail = out_dim - r;
            if (hi - idx < avail) avail = hi - idx;
            const block_q8 *a = j->act_q8 + (size_t)t * nb;
            float *yt = j->out + (size_t)t * out_dim + r;
            if (avail >= 4) {
                float o[4];
                dot4_q8_0_q8(nb, w + (size_t)r * nb, nb, a, o);
                if (j->bias) {
                    yt[0] = o[0] + j->bias[r + 0]; yt[1] = o[1] + j->bias[r + 1];
                    yt[2] = o[2] + j->bias[r + 2]; yt[3] = o[3] + j->bias[r + 3];
                } else {
                    yt[0] = o[0]; yt[1] = o[1]; yt[2] = o[2]; yt[3] = o[3];
                }
                idx += 4;
            } else {
                float val = dot_q8_0_q8(nb, w + (size_t)r * nb, a);
                *yt = j->bias ? val + j->bias[r] : val;
                idx += 1;
            }
        }
    }
}

typedef struct {
    const float *in;
    block_q8 *act_q8;
    int n_tok, dim, n_blocks;
    const float *norm_w;
    float eps;
    float *tmp;
    pool *pool;
} vis_quant_job;

static void vis_norm_quant_job(void *c, int tid, int nt) {
    (void)nt;
    vis_quant_job *j = c;
    float *buf = j->tmp + (size_t)tid * j->dim;
    int lo, hi;
    while (pool_next(j->pool, j->n_tok, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            const float *src = j->in + (size_t)t * j->dim;
            if (j->norm_w) {
                vis_rmsnorm(src, j->norm_w, buf, j->dim, j->eps);
                quantize_q8(buf, j->act_q8 + (size_t)t * j->n_blocks, j->dim);
            } else {
                quantize_q8(src, j->act_q8 + (size_t)t * j->n_blocks, j->dim);
            }
        }
    }
}

typedef struct {
    const vis_mat *mat;
    const float *bias;
    const float *act_x;
    int n_tok;
    float *out;
    pool *pool;
} vis_f16_mm_job;

static void f16_mm_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_f16_mm_job *j = c;
    const int total = j->n_tok * j->mat->out;
    const int in_dim = j->mat->in, out_dim = j->mat->out;
    const int type = j->mat->type, nb = in_dim / QK;
    int lo, hi;
    while (pool_next_guided(j->pool, total, 256, 16, &lo, &hi)) {
        for (int idx = lo; idx < hi;) {
            int t = idx / out_dim, r = idx % out_dim;
            int avail = out_dim - r;
            if (hi - idx < avail) avail = hi - idx;
            const float *a = j->act_x + (size_t)t * in_dim;
            float *yt = j->out + (size_t)t * out_dim + r;
            if ((type == GT_F16 || type == GT_BF16 || type == GT_Q4_0) && avail >= 4) {
                float o[4];
                if (type == GT_Q4_0)
                    dot4_q4_0_f32(nb, (const block_q4_0 *)j->mat->w + (size_t)r * nb, nb, a, o);
                else if (type == GT_BF16)
                    dot4_bf16_f32(in_dim, (const uint16_t *)j->mat->w + (size_t)r * in_dim, in_dim, a, o);
                else
                    dot4_f16_f32(in_dim, (const uint16_t *)j->mat->w + (size_t)r * in_dim, in_dim, a, o);
                if (j->bias) {
                    yt[0] = o[0] + j->bias[r + 0]; yt[1] = o[1] + j->bias[r + 1];
                    yt[2] = o[2] + j->bias[r + 2]; yt[3] = o[3] + j->bias[r + 3];
                } else {
                    yt[0] = o[0]; yt[1] = o[1]; yt[2] = o[2]; yt[3] = o[3];
                }
                idx += 4;
            } else {
                float val = (type == GT_Q4_0)
                    ? dot_q4_0_f32(nb, (const block_q4_0 *)j->mat->w + (size_t)r * nb, a)
                    : (type == GT_BF16)
                    ? dot_bf16_f32(in_dim, (const uint16_t *)j->mat->w + (size_t)r * in_dim, a)
                    : (type == GT_F32)
                    ? dot_f32((const float *)j->mat->w + (size_t)r * in_dim, a, in_dim)
                    : dot_f16_f32(in_dim, (const uint16_t *)j->mat->w + (size_t)r * in_dim, a);
                *yt = j->bias ? val + j->bias[r] : val;
                idx += 1;
            }
        }
    }
}

typedef struct {
    const float *in;
    float *out;
    int n_tok, dim;
    const float *norm_w;
    float eps;
    pool *pool;
} vis_norm_f32_job;

static void vis_norm_f32_job_fn(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_norm_f32_job *j = c;
    int lo, hi;
    while (pool_next(j->pool, j->n_tok, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            vis_rmsnorm(j->in + (size_t)t * j->dim, j->norm_w, j->out + (size_t)t * j->dim, j->dim, j->eps);
        }
    }
}

static void vis_linear(pool *p, const vis_mat *m, const float *bias,
                       const float *x, const float *norm_w, float eps,
                       block_q8 *aq, float *tmp, int n_tok, float *y) {
    if (m->type == GT_Q8_0) {
        const int nb = m->in / QK;
        vis_quant_job qj = { x, aq, n_tok, m->in, nb, norm_w, eps, tmp, p };
        pool_run(p, vis_norm_quant_job, &qj);
        vis_q8_mm_job mj = { m, bias, aq, n_tok, nb, y, p };
        pool_run(p, q8_mm_job, &mj);
    } else {
        const float *ax = x;
        if (norm_w) {
            float *xf = (float *)(void *)aq;
            vis_norm_f32_job nj = { x, xf, n_tok, m->in, norm_w, eps, p };
            pool_run(p, vis_norm_f32_job_fn, &nj);
            ax = xf;
        } else if (x == y) {
            float *xf = (float *)(void *)aq;
            memcpy(xf, x, (size_t)n_tok * (size_t)m->in * sizeof(float));
            ax = xf;
        }
        vis_f16_mm_job mj = { m, bias, ax, n_tok, y, p };
        pool_run(p, f16_mm_job, &mj);
    }
}

typedef struct {
    const float *in;   /* [grid_h * grid_w, 3 * n_embd] = [B | C | X] */
    const float *weights;    /* [n_embd, 3, 3] */
    float *out;        /* [grid_h * grid_w, n_embd] */
    int grid_h, grid_w, n_embd;
    pool *pool;
} vis_conv2d_job;

static void conv2d_spatial_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_conv2d_job *j = c;
    const int E = j->n_embd, hp = j->grid_h, wp = j->grid_w, np = hp * wp;
    int lo, hi;
    while (pool_next(j->pool, np, 1, &lo, &hi)) {
        for (int p = lo; p < hi; p++) {
            int pr = p / wp, pc = p % wp;
            const float *C = j->in + (size_t)p * 3 * E + E;
            float *dst = j->out + (size_t)p * E;
            for (int ch = 0; ch < E; ch++) {
                float acc = 0.0f;
                const float *wc = j->weights + (size_t)ch * 9;
                for (int ky = 0; ky < 3; ky++) {
                    int nr = pr + ky - 1;
                    if (nr < 0 || nr >= hp) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int nc = pc + kx - 1;
                        if (nc < 0 || nc >= wp) continue;
                        const float *nb = j->in + (size_t)(nr * wp + nc) * 3 * E;
                        float bx = nb[ch] * nb[2 * E + ch];
                        acc += bx * wc[ky * 3 + kx];
                    }
                }
                dst[ch] = C[ch] * acc;
            }
        }
    }
}

typedef struct {
    const xellm_vision *vision;
    const vis_layer *layer;
    float *q, *k, *v_buf, *out;
    int n_patches, grid_w;
} vis_attn_job;

static void apply_rope_2d(float *vec, int hd, int y, int x) {
    const int qd = hd / 2; /* 32 */
    const int hq = qd / 2; /* 16 */
    for (int i = 0; i < hq; i++) {
        float freq = powf(10000.0f, -2.0f * (float)i / (float)qd);
        float ay = (float)y * freq, cy = cosf(ay), sy = sinf(ay);
        float y0 = vec[i], y1 = vec[i + qd];
        vec[i]      = y0 * cy - y1 * sy;
        vec[i + qd] = y0 * sy + y1 * cy;

        float ax = (float)x * freq, cx = cosf(ax), sx = sinf(ax);
        float x0 = vec[hq + i], x1 = vec[hq + i + qd];
        vec[hq + i]      = x0 * cx - x1 * sx;
        vec[hq + i + qd] = x0 * sx + x1 * cx;
    }
}

static void vis_qk_prep_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_attn_job *j = c;
    const xellm_vision *v = j->vision;
    const int H = v->n_head, KV = v->n_kv_head, D = v->head_dim;
    int lo, hi;
    while (pool_next(v->pool, j->n_patches, 1, &lo, &hi)) {
        for (int p = lo; p < hi; p++) {
            int y = p / j->grid_w, x = p % j->grid_w;
            for (int h = 0; h < H; h++) {
                float *qh = j->q + ((size_t)p * H + h) * D;
                if (v->arch != VIS_ARCH_QWEN3VL) vis_rmsnorm(qh, j->layer->q_norm, qh, D, v->eps);
                apply_rope_2d(qh, D, y, x);
            }
            for (int kvh = 0; kvh < KV; kvh++) {
                float *kh = j->k + ((size_t)p * KV + kvh) * D;
                if (v->arch != VIS_ARCH_QWEN3VL) vis_rmsnorm(kh, j->layer->k_norm, kh, D, v->eps);
                apply_rope_2d(kh, D, y, x);
            }
        }
    }
}

static void vis_attn_job_fn(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_attn_job *j = c;
    const xellm_vision *v = j->vision;
    const int H = v->n_head, KV = v->n_kv_head, D = v->head_dim, grp = H / KV;
    const int np = j->n_patches;
    const float sc = 1.0f / sqrtf((float)D);
    int lo, hi;
    while (pool_next(v->pool, np * H, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int p = idx / H, h = idx % H, kvh = h / grp;
            const float *qh = j->q + ((size_t)p * H + h) * D;
            float m = -INFINITY, l = 0.0f;
            float acc[128] = { 0 };
            for (int kp = 0; kp < np; kp++) {
                const float *kh = j->k + ((size_t)kp * KV + kvh) * D;
                const float *vh = j->v_buf + ((size_t)kp * KV + kvh) * D;
                float s = dot_f32(qh, kh, D) * sc;
                if (s > m) {
                    float alpha = expf(m - s);
                    l = l * alpha + 1.0f;
                    m = s;
                    for (int d = 0; d < D; d++) acc[d] = acc[d] * alpha + vh[d];
                } else {
                    float beta = expf(s - m);
                    l += beta;
                    for (int d = 0; d < D; d++) acc[d] += beta * vh[d];
                }
            }
            float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
            float *oh = j->out + ((size_t)p * H + h) * D;
            for (int d = 0; d < D; d++) oh[d] = acc[d] * inv_l;
        }
    }
}


static int encode_gemma4uv(xellm_vision *v, const xellm_image *img,
                           float **embd_out, int *n_tokens_out,
                           int *grid_w_out, int *grid_h_out) {
    int dw = 0, dh = 0, n_vis = 0;
    xellm_vision_target_size(v, img->width, img->height, &dw, &dh, &n_vis);
    const int mps = v->patch_size * v->merge_size;
    const int gw = dw / mps, gh = dh / mps, pdim = 3 * mps * mps, E = v->n_embd;
    if (gw <= 0 || gh <= 0 || gw > v->g4_pos_len || gh > v->g4_pos_len || n_vis != gw * gh)
        return -1;
    float *rgb = xellm_vis_preprocess(v, img, dw, dh);
    if (!rgb) return -1;

    float *patches = malloc((size_t)n_vis * (size_t)pdim * sizeof(float));
    float *h       = malloc((size_t)n_vis * (size_t)E * sizeof(float));
    float *out     = malloc((size_t)n_vis * (size_t)v->proj_dim * sizeof(float));
    const int need_q8 = (v->g4_patch_embd.type == GT_Q8_0 || v->g4_proj.type == GT_Q8_0);
    const int max_in = pdim > E ? pdim : E;
    block_q8 *aq = need_q8 ? malloc((size_t)n_vis * (size_t)(max_in / QK) * sizeof(block_q8)) : NULL;
    float *tmp   = need_q8 ? malloc((size_t)64 * (size_t)max_in * sizeof(float)) : NULL;
    if (!patches || !h || !out || (need_q8 && (!aq || !tmp))) {
        free(rgb); free(patches); free(h); free(out); free(aq); free(tmp);
        return -1;
    }

    for (int p = 0; p < n_vis; p++) {
        int pr = p / gw, pc = p % gw;
        int y0 = pr * mps, x0 = pc * mps;
        float *dst = patches + (size_t)p * pdim;
        for (int ch = 0; ch < 3; ch++) {
            for (int py = 0; py < mps; py++) {
                const float *row = rgb + ((size_t)(y0 + py) * dw + x0) * 3;
                float *drow = dst + (size_t)(ch * mps + py) * mps;
                for (int px = 0; px < mps; px++)
                    drow[px] = row[px * 3 + ch];
            }
        }
        vis_layernorm(dst, v->g4_norm1_w, v->g4_norm1_b, dst, pdim, v->eps);
    }
    free(rgb);

    if (v->prog_cb) v->prog_cb(v->prog_user, 0, 2);
    pool_enter(v->pool);
    vis_linear(v->pool, &v->g4_patch_embd, v->patch_bias, patches, NULL, v->eps, aq, tmp, n_vis, h);
    if (v->abort_flag && *v->abort_flag) {
        pool_leave(v->pool);
        free(patches); free(h); free(out); free(aq); free(tmp);
        return -3;
    }
    const float *pos_x = v->positions;
    const float *pos_y = v->positions + (size_t)v->g4_pos_len * E;
    for (int p = 0; p < n_vis; p++) {
        int pr = p / gw, pc = p % gw;
        float *hp = h + (size_t)p * E;
        vis_layernorm(hp, v->g4_norm2_w, v->g4_norm2_b, hp, E, v->eps);
        const float *px = pos_x + (size_t)pc * E;
        const float *py = pos_y + (size_t)pr * E;
        for (int d = 0; d < E; d++) hp[d] += px[d] + py[d];
        vis_layernorm(hp, v->g4_norm3_w, v->g4_norm3_b, hp, E, v->eps);
    }
    if (v->prog_cb) v->prog_cb(v->prog_user, 1, 2);
    vis_linear(v->pool, &v->g4_proj, NULL, h, NULL, v->eps, aq, tmp, n_vis, out);
    pool_leave(v->pool);
    if (v->prog_cb) v->prog_cb(v->prog_user, 2, 2);

    free(patches);
    free(h);
    free(aq);
    free(tmp);
    *embd_out = out;
    if (n_tokens_out) *n_tokens_out = n_vis;
    if (grid_w_out) *grid_w_out = gw;
    if (grid_h_out) *grid_h_out = gh;
    return 0;
}

int xellm_vision_encode(xellm_vision *v, const xellm_image *img,
                      float **embd_out, int *n_tokens_out,
                      int *grid_w_out, int *grid_h_out) {
    if (!v || !img || !img->rgb || !embd_out) return -1;
    if (v->arch == VIS_ARCH_GEMMA4)
        return encode_gemma4uv(v, img, embd_out, n_tokens_out, grid_w_out, grid_h_out);
    int dw = 0, dh = 0, n_vis = 0;
    xellm_vision_target_size(v, img->width, img->height, &dw, &dh, &n_vis);
    const int is_ink = (v->arch == VIS_ARCH_INKLING2);
    const int wp = dw / v->patch_size, hp = dh / v->patch_size, np = wp * hp;
    const int seq = np + (is_ink ? 1 : 0);
    const int E = v->n_embd, FF = v->n_ff, KVD = v->n_kv_head * v->head_dim;
    const int merged_dim = E * v->merge_size * v->merge_size;

    float *rgb = xellm_vis_preprocess(v, img, dw, dh);
    if (!rgb) return -1;

    if (v->gpu && (v->gpu_force || np >= 16)) {
        float *out_gpu = malloc((size_t)n_vis * (size_t)v->proj_dim * sizeof(float));
        if (out_gpu) {
            int grc = xellm_vision_encode_gpu(v, rgb, dw, wp, hp, n_vis, out_gpu);
            if (grc == 0) {
                free(rgb);
                *embd_out = out_gpu;
                if (n_tokens_out) *n_tokens_out = n_vis;
                if (grid_w_out) *grid_w_out = wp / v->merge_size;
                if (grid_h_out) *grid_h_out = hp / v->merge_size;
                return 0;
            }
            free(out_gpu);
            if (grc == -3) { free(rgb); return -3; }
        }
    }

    int max_in = FF > merged_dim ? FF : merged_dim;
    if (E > max_in) max_in = E;

    float *x      = malloc((size_t)seq * E * sizeof(float));
    float *b0     = malloc((size_t)seq * (3 * E > FF ? 3 * E : FF) * sizeof(float));
    float *b1     = malloc((size_t)seq * (FF > E ? FF : E) * sizeof(float));
    float *b2     = malloc((size_t)seq * E * sizeof(float));
    float *b3     = malloc((size_t)seq * KVD * sizeof(float));
    float *merged = malloc((size_t)n_vis * merged_dim * sizeof(float));
    float *mm_h   = malloc((size_t)n_vis * merged_dim * sizeof(float));
    float *out    = malloc((size_t)n_vis * v->proj_dim * sizeof(float));
    size_t aq_bytes = (size_t)(seq > n_vis ? seq : n_vis) * (size_t)max_in * sizeof(float);
    block_q8 *aq  = malloc(aq_bytes);
    float *tmp    = malloc((size_t)64 * max_in * sizeof(float));

    if (!x || !b0 || !b1 || !b2 || !b3 || !merged || !mm_h || !out || !aq || !tmp) {
        free(rgb); free(x); free(b0); free(b1); free(b2); free(b3);
        free(merged); free(mm_h); free(out); free(aq); free(tmp);
        return -1;
    }

    pool_enter(v->pool);
    const int prog_total = v->n_layer + 2;
    if (v->prog_cb) v->prog_cb(v->prog_user, 0, prog_total);

    if (is_ink) {
        for (int d = 0; d < E; d++) x[d] = v->class_embd[d] + v->class_pos_embd[d];
        vis_layernorm(x, v->pre_ln_w, v->pre_ln_b, x, E, v->eps);
    }
    vis_patch_job pj = { v, rgb, dw, wp, hp, x };
    pool_run(v->pool, patch_embd_job, &pj);
    free(rgb);
    if (v->prog_cb) v->prog_cb(v->prog_user, 1, prog_total);

    for (int l = 0; l < v->n_layer; l++) {
        if (v->abort_flag && *v->abort_flag) {
            pool_leave(v->pool);
            free(x); free(b0); free(b1); free(b2); free(b3);
            free(merged); free(mm_h); free(out); free(aq); free(tmp);
            return -3;
        }
        const vis_layer *L = &v->layers[l];
        if (is_ink) {
            for (int p = 0; p < seq; p++)
                vis_layernorm(x + (size_t)p * E, L->ln1, L->ln1_b, b2 + (size_t)p * E, E, v->eps);
            vis_linear(v->pool, &L->wq, L->q_b, b2, NULL, v->eps, aq, tmp, seq, b0);
            vis_linear(v->pool, &L->wk, L->k_b, b2, NULL, v->eps, aq, tmp, seq, b1);
            vis_linear(v->pool, &L->wv, L->v_b, b2, NULL, v->eps, aq, tmp, seq, b3);
            vis_attn_job aj = { v, L, b0, b1, b3, b2, seq, wp };
            pool_run(v->pool, vis_attn_job_fn, &aj);
            vis_linear(v->pool, &L->wo, L->o_b, b2, NULL, v->eps, aq, tmp, seq, b2);
            for (int p = 0; p < seq; p++) {
                float *xp = x + (size_t)p * E, *bp = b2 + (size_t)p * E;
                for (int d = 0; d < E; d++) xp[d] += bp[d] * L->ls1[d];
            }

            for (int p = 0; p < seq; p++)
                vis_layernorm(x + (size_t)p * E, L->ln2, L->ln2_b, b2 + (size_t)p * E, E, v->eps);
            vis_linear(v->pool, &L->ffn_up, L->up_b, b2, NULL, v->eps, aq, tmp, seq, b0);
            for (size_t i = 0; i < (size_t)seq * FF; i++) {
                float g = b0[i];
                b0[i] = 0.5f * g * (1.0f + erff(g * 0.7071067811865475f));
            }
            vis_linear(v->pool, &L->ffn_down, L->down_b, b0, NULL, v->eps, aq, tmp, seq, b2);
            for (int p = 0; p < seq; p++) {
                float *xp = x + (size_t)p * E, *bp = b2 + (size_t)p * E;
                for (int d = 0; d < E; d++) xp[d] += bp[d] * L->ls2[d];
            }
            if (v->prog_cb) v->prog_cb(v->prog_user, l + 2, prog_total);
            continue;
        }
        if (v->arch == VIS_ARCH_QWEN3VL) {
            for (int p = 0; p < np; p++)
                vis_layernorm(x + (size_t)p * E, L->ln1, L->ln1_b, b2 + (size_t)p * E, E, v->eps);
            vis_linear(v->pool, &L->wq, L->qkv_b, b2, NULL, v->eps, aq, tmp, np, b0);
            for (int p = 0; p < np; p++) {
                const float *qkv = b0 + (size_t)p * 3 * E;
                memcpy(b1 + (size_t)p * E, qkv, (size_t)E * sizeof(float));
                memcpy(b2 + (size_t)p * E, qkv + E, (size_t)E * sizeof(float));
                memcpy(b3 + (size_t)p * E, qkv + 2 * E, (size_t)E * sizeof(float));
            }
            vis_attn_job aj = { v, L, b1, b2, b3, b0, np, wp };
            pool_run(v->pool, vis_qk_prep_job, &aj);
            pool_run(v->pool, vis_attn_job_fn, &aj);
            vis_linear(v->pool, &L->wo, L->o_b, b0, NULL, v->eps, aq, tmp, np, b2);
        } else if (L->is_conv) {
            vis_linear(v->pool, &L->conv_in, NULL, x, L->ln1, v->eps, aq, tmp, np, b0);
            vis_conv2d_job cj = { b0, L->conv_spatial, b1, hp, wp, E, v->pool };
            pool_run(v->pool, conv2d_spatial_job, &cj);
            vis_linear(v->pool, &L->conv_out, NULL, b1, NULL, v->eps, aq, tmp, np, b2);
        } else {
            vis_linear(v->pool, &L->wq, NULL, x, L->ln1, v->eps, aq, tmp, np, b0);
            vis_linear(v->pool, &L->wk, NULL, x, L->ln1, v->eps, aq, tmp, np, b1);
            vis_linear(v->pool, &L->wv, NULL, x, L->ln1, v->eps, aq, tmp, np, b3);
            vis_attn_job aj = { v, L, b0, b1, b3, b2, np, wp };
            pool_run(v->pool, vis_qk_prep_job, &aj);
            pool_run(v->pool, vis_attn_job_fn, &aj);
            vis_linear(v->pool, &L->wo, NULL, b2, NULL, v->eps, aq, tmp, np, b2);
        }
        for (size_t i = 0; i < (size_t)np * E; i++) x[i] += b2[i];

        if (v->arch == VIS_ARCH_QWEN3VL) {
            for (int p = 0; p < np; p++)
                vis_layernorm(x + (size_t)p * E, L->ln2, L->ln2_b, b2 + (size_t)p * E, E, v->eps);
            vis_linear(v->pool, &L->ffn_up, L->up_b, b2, NULL, v->eps, aq, tmp, np, b0);
            for (size_t i = 0; i < (size_t)np * FF; i++) {
                const float g = b0[i];
                b0[i] = 0.5f * g * (1.0f + tanhf(0.79788456f * g * (1.0f + 0.044715f * g * g)));
            }
            vis_linear(v->pool, &L->ffn_down, L->down_b, b0, NULL, v->eps, aq, tmp, np, b2);
        } else {
            vis_linear(v->pool, &L->ffn_gate, NULL, x, L->ln2, v->eps, aq, tmp, np, b0);
            vis_linear(v->pool, &L->ffn_up,   NULL, x, L->ln2, v->eps, aq, tmp, np, b1);
            for (size_t i = 0; i < (size_t)np * FF; i++) {
                float g = b0[i];
                b0[i] = (g / (1.0f + expf(-g))) * b1[i];
            }
            vis_linear(v->pool, &L->ffn_down, NULL, b0, NULL, v->eps, aq, tmp, np, b2);
        }
        for (size_t i = 0; i < (size_t)np * E; i++) x[i] += b2[i];
        if (v->prog_cb) v->prog_cb(v->prog_user, l + 2, prog_total);
    }

    /* Projector: optional input LayerNorm + ms x ms spatial merge + 2-layer GELU MLP */
    const float *patch_base = is_ink ? (x + E) : x;
    if (!is_ink) {
        for (int p = 0; p < np; p++)
            vis_layernorm(x + (size_t)p * E, v->mm_in_norm_w, v->mm_in_norm_b, x + (size_t)p * E, E, v->arch == VIS_ARCH_QWEN3VL ? v->eps : 1e-6f);
    }

    const int ms = v->merge_size, mh = hp / ms, mw = wp / ms;
    for (int mr = 0; mr < mh; mr++) {
        for (int mc = 0; mc < mw; mc++) {
            float *dst = merged + ((size_t)mr * mw + mc) * merged_dim;
            int idx = 0;
            for (int dr = 0; dr < ms; dr++) {
                for (int dc = 0; dc < ms; dc++) {
                    int p = (mr * ms + dr) * wp + (mc * ms + dc);
                    memcpy(dst + (size_t)idx * E, patch_base + (size_t)p * E, (size_t)E * sizeof(float));
                    idx++;
                }
            }
        }
    }

    vis_linear(v->pool, &v->mm0, v->mm0_b, merged, NULL, v->eps, aq, tmp, n_vis, mm_h);
    for (size_t i = 0; i < (size_t)n_vis * merged_dim; i++) {
        float g = mm_h[i];
        mm_h[i] = 0.5f * g * (1.0f + erff(g * 0.7071067811865475f));
    }
    vis_linear(v->pool, &v->mm2, v->mm2_b, mm_h, NULL, v->eps, aq, tmp, n_vis, out);
    pool_leave(v->pool);
    if (v->prog_cb) v->prog_cb(v->prog_user, prog_total, prog_total);

    free(x); free(b0); free(b1); free(b2); free(b3);
    free(merged); free(mm_h); free(aq); free(tmp);

    *embd_out = out;
    if (n_tokens_out) *n_tokens_out = n_vis;
    if (grid_w_out) *grid_w_out = mw;
    if (grid_h_out) *grid_h_out = mh;
    return 0;
}

void xellm_vis_patch_embd(const xellm_vision *v, const float *rgb, int dw, int wp, int hp, float *out) {
    if (v->arch == VIS_ARCH_INKLING2) {
        const int E = v->n_embd;
        for (int d = 0; d < E; d++) out[d] = v->class_embd[d] + v->class_pos_embd[d];
        vis_layernorm(out, v->pre_ln_w, v->pre_ln_b, out, E, v->eps);
    }
    vis_patch_job pj = { v, rgb, dw, wp, hp, out };
    pool_enter(v->pool);
    pool_run(v->pool, patch_embd_job, &pj);
    pool_leave(v->pool);
}
