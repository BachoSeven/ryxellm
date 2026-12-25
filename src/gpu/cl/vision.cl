/* Non-XMX vision encoder kernels. */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_layernorm_f16(
    __global const float * restrict x,
    __global const float * restrict w,
    __global const float * restrict b,
    __global half * restrict dst_f16,
    int n_tok, int E, float eps)
{
    __local float slm_s[8];
    __local float slm_q[8];
    const int t = (int)get_group_id(0);
    if (t >= n_tok) return;
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    __global const float *xp = x + (size_t)t * E;
    float sum = 0.0f;
    for (int i = lid; i < E; i += 64) sum += xp[i];
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_s[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_s[lane]);
        if (lane == 0) slm_s[0] = tot / (float)E;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float mean = slm_s[0];
    float var = 0.0f;
    for (int i = lid; i < E; i += 64) {
        float d = xp[i] - mean;
        var = fma(d, d, var);
    }
    float sg_var = sub_group_reduce_add(var);
    if (lane == 0) slm_q[sg_id] = sg_var;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_q[lane]);
        if (lane == 0) slm_q[0] = rsqrt(tot / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_std = slm_q[0];
    __global half *dp = dst_f16 + (size_t)t * E;
    for (int i = lid; i < E; i += 64) {
        float v = (xp[i] - mean) * inv_std * w[i] + b[i];
        dp[i] = convert_half(v);
    }
}

__kernel void vis_bias_gelu_f16(
    __global const float * restrict src,
    __global const float * restrict bias,
    __global half * restrict dst_f16,
    int n_tok, int D, int use_erf)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * D) return;
    const int d = gid % D;
    float g = src[gid] + (bias ? bias[d] : 0.0f);
    float y = use_erf
        ? (0.5f * g * (1.0f + erf(g * 0.7071067811865475f)))
        : (0.5f * g * (1.0f + tanh(0.79788456f * g * (1.0f + 0.044715f * g * g))));
    dst_f16[gid] = convert_half(y);
}

__kernel void vis_bias_add_res(
    __global float * restrict x,
    __global const float * restrict src,
    __global const float * restrict bias,
    int n_tok, int E)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * E) return;
    const int e = gid % E;
    x[gid] += src[gid] + (bias ? bias[e] : 0.0f);
}

__kernel void vis_bias_ls_add_res(
    __global float * restrict x,
    __global const float * restrict src,
    __global const float * restrict bias,
    __global const float * restrict ls,
    int n_tok, int E)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * E) return;
    const int e = gid % E;
    float v = src[gid] + (bias ? bias[e] : 0.0f);
    x[gid] += ls ? (v * ls[e]) : v;
}

__kernel void vis_add_bias_f32(
    __global float * restrict dst,
    __global const float * restrict bias,
    int n_tok, int D)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * D) return;
    dst[gid] += bias[gid % D];
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_qkv_prep_rope(
    __global const float * restrict qkv_in,
    __global const float * restrict qkv_b,
    __global float * restrict q,
    __global float * restrict k,
    __global float * restrict v,
    __global const float * restrict q_norm,
    __global const float * restrict k_norm,
    int np, int wp, int H, int KV, int D, float eps, int is_fused)
{
    __local float slm_vec[128];
    __local float slm_sum[8];
    const int p = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    if (p >= np || h >= H) return;
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int y = p / wp;
    const int x = p - y * wp;
    const int E = H * D;
    const int qd = D >> 1;
    const int hq = qd >> 1;

    /* Q */
    __global float *qh = q + ((size_t)p * H + h) * D;
    for (int d = lid; d < D; d += 64) {
        slm_vec[d] = is_fused ? (qkv_in[(size_t)p * (3 * E) + h * D + d] + qkv_b[h * D + d]) : qh[d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!is_fused && q_norm) {
        float ss = 0.0f;
        for (int d = lid; d < D; d += 64) ss = fma(slm_vec[d], slm_vec[d], ss);
        float sgs = sub_group_reduce_add(ss);
        if (lane == 0) slm_sum[sg_id] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_id == 0) {
            float tot = sub_group_reduce_add(slm_sum[lane]);
            if (lane == 0) slm_sum[0] = rsqrt(tot / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv = slm_sum[0];
        for (int d = lid; d < D; d += 64) slm_vec[d] *= inv * q_norm[d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = lid; i < hq; i += 64) {
        float freq = pow(10000.0f, -2.0f * (float)i / (float)qd);
        float ay = (float)y * freq, cy = cos(ay), sy = sin(ay);
        float y0 = slm_vec[i], y1 = slm_vec[i + qd];
        slm_vec[i]      = y0 * cy - y1 * sy;
        slm_vec[i + qd] = y0 * sy + y1 * cy;
        float ax = (float)x * freq, cx = cos(ax), sx = sin(ax);
        float x0 = slm_vec[hq + i], x1 = slm_vec[hq + i + qd];
        slm_vec[hq + i]      = x0 * cx - x1 * sx;
        slm_vec[hq + i + qd] = x0 * sx + x1 * cx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = lid; d < D; d += 64) qh[d] = slm_vec[d];

    /* K (and V if fused) */
    if (h < KV) {
        barrier(CLK_LOCAL_MEM_FENCE);
        __global float *kh = k + ((size_t)p * KV + h) * D;
        for (int d = lid; d < D; d += 64) {
            slm_vec[d] = is_fused ? (qkv_in[(size_t)p * (3 * E) + E + h * D + d] + qkv_b[E + h * D + d]) : kh[d];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!is_fused && k_norm) {
            float ss = 0.0f;
            for (int d = lid; d < D; d += 64) ss = fma(slm_vec[d], slm_vec[d], ss);
            float sgs = sub_group_reduce_add(ss);
            if (lane == 0) slm_sum[sg_id] = sgs;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg_id == 0) {
                float tot = sub_group_reduce_add(slm_sum[lane]);
                if (lane == 0) slm_sum[0] = rsqrt(tot / (float)D + eps);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float inv = slm_sum[0];
            for (int d = lid; d < D; d += 64) slm_vec[d] *= inv * k_norm[d];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int i = lid; i < hq; i += 64) {
            float freq = pow(10000.0f, -2.0f * (float)i / (float)qd);
            float ay = (float)y * freq, cy = cos(ay), sy = sin(ay);
            float y0 = slm_vec[i], y1 = slm_vec[i + qd];
            slm_vec[i]      = y0 * cy - y1 * sy;
            slm_vec[i + qd] = y0 * sy + y1 * cy;
            float ax = (float)x * freq, cx = cos(ax), sx = sin(ax);
            float x0 = slm_vec[hq + i], x1 = slm_vec[hq + i + qd];
            slm_vec[hq + i]      = x0 * cx - x1 * sx;
            slm_vec[hq + i + qd] = x0 * sx + x1 * cx;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int d = lid; d < D; d += 64) kh[d] = slm_vec[d];
        if (is_fused) {
            __global float *vh = v + ((size_t)p * KV + h) * D;
            for (int d = lid; d < D; d += 64)
                vh[d] = qkv_in[(size_t)p * (3 * E) + 2 * E + h * D + d] + qkv_b[2 * E + h * D + d];
        }
    }
}

/* Bidirectional online-softmax ViT FlashAttention: 8 query tokens/WG (64 threads = 8 SIMD8), BK=16 SLM. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_attn_bidir_f16(
    __global const float * restrict q,
    __global const float * restrict k,
    __global const float * restrict v,
    __global half * restrict out_f16,
    int np, int H, int KV, int D, float scale)
{
    __local float slm_k[16 * 128];
    __local float slm_v[16 * 128];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int p     = (int)get_group_id(0) * 8 + sg_id;
    const int h     = (int)get_group_id(1);
    const int kvh   = h / (H / KV);
    const int nd    = (D + 7) >> 3;

    float qv[16];
    float acc[16];
    for (int c = 0; c < 16; c++) { qv[c] = 0.0f; acc[c] = 0.0f; }
    if (p < np) {
        __global const float *qp = q + ((size_t)p * H + h) * D;
        for (int c = 0; c < nd; c++) {
            int d = c * 8 + lane;
            if (d < D) qv[c] = qp[d];
        }
    }

    float m = -INFINITY;
    float l = 0.0f;
    const size_t kv_stride = (size_t)KV * D;
    const size_t kv_hoff   = (size_t)kvh * D;

    for (int k0 = 0; k0 < np; k0 += 16) {
        const int bk = np - k0 < 16 ? np - k0 : 16;
        const int tot = bk * D;
        for (int idx = lid; idx < tot; idx += 64) {
            int j = idx / D;
            int d = idx - j * D;
            size_t off = (size_t)(k0 + j) * kv_stride + kv_hoff + d;
            slm_k[idx] = k[off];
            slm_v[idx] = v[off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (p < np) {
            for (int j = 0; j < bk; j++) {
                const int base = j * D;
                float dot = 0.0f;
                for (int c = 0; c < nd; c++) {
                    int d = c * 8 + lane;
                    if (d < D) dot = fma(qv[c], slm_k[base + d], dot);
                }
                float s = sub_group_reduce_add(dot) * scale;
                if (s > m) {
                    float alpha = exp(m - s);
                    l = l * alpha + 1.0f;
                    m = s;
                    for (int c = 0; c < nd; c++) {
                        int d = c * 8 + lane;
                        if (d < D) acc[c] = fma(acc[c], alpha, slm_v[base + d]);
                    }
                } else {
                    float beta = exp(s - m);
                    l += beta;
                    for (int c = 0; c < nd; c++) {
                        int d = c * 8 + lane;
                        if (d < D) acc[c] = fma(beta, slm_v[base + d], acc[c]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (p < np) {
        float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
        __global half *op = out_f16 + ((size_t)p * H + h) * D;
        for (int c = 0; c < nd; c++) {
            int d = c * 8 + lane;
            if (d < D) op[d] = convert_half(acc[c] * inv_l);
        }
    }
}

/* XMX-accelerated bidirectional ViT FlashAttention: 64 query tokens/WG (8 SIMD8, 8 tok/SG), BK=16, D%16==0, D<=128. */

__kernel void vis_conv2d_spatial_f16(
    __global const float * restrict in,
    __global const float * restrict w,
    __global half * restrict out_f16,
    int hp, int wp, int E)
{
    const int gid = (int)get_global_id(0);
    const int np = hp * wp;
    if (gid >= np * E) return;
    const int p  = gid / E;
    const int ch = gid - p * E;
    const int pr = p / wp;
    const int pc = p - pr * wp;

    __global const float *wc = w + (size_t)ch * 9;
    float acc = 0.0f;
    for (int ky = 0; ky < 3; ky++) {
        int nr = pr + ky - 1;
        if (nr < 0 || nr >= hp) continue;
        for (int kx = 0; kx < 3; kx++) {
            int nc = pc + kx - 1;
            if (nc < 0 || nc >= wp) continue;
            __global const float *nb = in + (size_t)(nr * wp + nc) * (3 * E);
            float bx = nb[ch] * nb[2 * E + ch];
            acc = fma(bx, wc[ky * 3 + kx], acc);
        }
    }
    float cval = in[(size_t)p * (3 * E) + E + ch];
    out_f16[gid] = convert_half(cval * acc);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_merge_norm_f16(
    __global const float * restrict x,
    __global const float * restrict norm_w,
    __global const float * restrict norm_b,
    __global half * restrict out_f16,
    int hp, int wp, int E, int ms, float eps)
{
    __local float slm_s[8];
    __local float slm_q[8];
    const int p = (int)get_group_id(0);
    const int np = hp * wp;
    if (p >= np) return;
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    __global const float *xp = x + (size_t)p * E;
    const int pr = p / wp, pc = p - pr * wp;
    const int mw = wp / ms;
    const int mr = pr / ms, mc = pc / ms;
    const int dr = pr - mr * ms, dc = pc - mc * ms;
    const int merged_dim = E * ms * ms;
    __global half *dp = out_f16 + (size_t)(mr * mw + mc) * merged_dim + (size_t)(dr * ms + dc) * E;
    if (!norm_w) {
        for (int i = lid; i < E; i += 64) dp[i] = convert_half(xp[i]);
        return;
    }
    float sum = 0.0f;
    for (int i = lid; i < E; i += 64) sum += xp[i];
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_s[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_s[lane]);
        if (lane == 0) slm_s[0] = tot / (float)E;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float mean = slm_s[0];
    float var = 0.0f;
    for (int i = lid; i < E; i += 64) {
        float d = xp[i] - mean;
        var = fma(d, d, var);
    }
    float sg_var = sub_group_reduce_add(var);
    if (lane == 0) slm_q[sg_id] = sg_var;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_q[lane]);
        if (lane == 0) slm_q[0] = rsqrt(tot / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_std = slm_q[0];
    for (int i = lid; i < E; i += 64) {
        float v = (xp[i] - mean) * inv_std * norm_w[i] + norm_b[i];
        dp[i] = convert_half(v);
    }
}

