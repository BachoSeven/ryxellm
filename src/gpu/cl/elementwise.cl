/* Elementwise, normalization, quantization, conv, GDN, hadamard, HC, QSA, and Inkling kernels. */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void rmsnorm_quant(
    __global const float *x, int ldx,
    __global const float *w,
    __global uchar *qa_bytes, int qstride_bytes,
    int n_tok, int E, float eps, __global float *norm_out)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    __global const float *xt = x + (size_t)tok * ldx;

    float sum = 0.0f;
    for (int i = lid * 4; i < E; i += 256) {
        float4 v = vload4(0, xt + i);
        sum += dot(v, v);
    }
    float inv_rms = rsqrt(reduce_wg_sum64(sum, sg_id, lane, slm_sum) / (float)E + eps);

    const int nb = E >> 5;
    __global uchar *qbase = qa_bytes + (size_t)tok * qstride_bytes;
    for (int b = sg_id; b < nb; b += 8) {
        int i = (b << 5) + lane * 4;
        float4 v = vload4(0, xt + i) * inv_rms * vload4(0, w + i);
        if (norm_out) vstore4(v, 0, norm_out + (size_t)tok * E + i);
        store_q8_block4(v, lane, qbase + (size_t)b * 40);
    }
}

__kernel void head_softcap(__global float *logits, int vocab, int n_tok, float cap) {
    const int r = (int)get_global_id(0), t = (int)get_global_id(1);
    if (r < vocab && t < n_tok) {
        const size_t i = (size_t)t * vocab + r;
        logits[i] = cap * tanh(logits[i] / cap);
    }
}


__attribute__((intel_reqd_sub_group_size(8)))
__kernel void silu_mul_quant(
    __global const float *gate, int ld_gate,
    __global const float *up,   int ld_up,
    __global uchar *qa_bytes,   int qstride_bytes,
    int n_tok, int FF, int act_type)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    __global const float *gt = gate + (size_t)tok * ld_gate;
    __global const float *ut = up   + (size_t)tok * ld_up;
    __global uchar *qbase    = qa_bytes + (size_t)tok * qstride_bytes;

    const int nb = FF >> 5;
    for (int b = sg_id; b < nb; b += 8) {
        int i = (b << 5) + lane * 4;
        float4 v = act_mul4(vload4(0, gt + i), vload4(0, ut + i), act_type);
        store_q8_block4(v, lane, qbase + (size_t)b * 40);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void postnorm_res(
    __global float *x, int ldx,
    __global const float *res, int ld_res,
    __global const float *w,
    int n_tok, int E, float eps, float out_scale)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    __global float *xt = x + (size_t)tok * ldx;
    __global const float *rt = res + (size_t)tok * ld_res;

    if (!w) {
        for (int i = lid * 4; i < E; i += 256)
            vstore4((vload4(0, xt + i) + vload4(0, rt + i)) * out_scale, 0, xt + i);
        return;
    }

    float sum = 0.0f;
    for (int i = lid * 4; i < E; i += 256) {
        float4 v = vload4(0, rt + i);
        sum += dot(v, v);
    }
    float inv_rms = rsqrt(reduce_wg_sum64(sum, sg_id, lane, slm_sum) / (float)E + eps);

    for (int i = lid * 4; i < E; i += 256) {
        float4 xn = vload4(0, xt + i) + (vload4(0, rt + i) * inv_rms) * vload4(0, w + i);
        vstore4(xn * out_scale, 0, xt + i);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void fused_add_rmsnorm_q8(
    __global float *x, int ldx,
    __global const float *res, int ld_res,
    __global const float *post_w,
    __global const float *next_w,
    __global uchar *qa_bytes, int qstride_bytes,
    int n_tok, int E, float eps, float out_scale)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    __global float *xt = x + (size_t)tok * ldx;
    __global const float *rt = res + (size_t)tok * ld_res;

    float inv_rms_res = 1.0f;
    if (post_w) {
        float sum_res = 0.0f;
        for (int i = lid * 4; i < E; i += 256) {
            float4 v = vload4(0, rt + i);
            sum_res += dot(v, v);
        }
        inv_rms_res = rsqrt(reduce_wg_sum64(sum_res, sg_id, lane, slm_sum) / (float)E + eps);
    }

    float sum_x = 0.0f;
    for (int i = lid * 4; i < E; i += 256) {
        float4 rn = post_w ? (vload4(0, rt + i) * inv_rms_res) * vload4(0, post_w + i) : vload4(0, rt + i);
        float4 xn = (vload4(0, xt + i) + rn) * out_scale;
        vstore4(xn, 0, xt + i);
        sum_x += dot(xn, xn);
    }
    float inv_rms_x = rsqrt(reduce_wg_sum64(sum_x, sg_id, lane, slm_sum) / (float)E + eps);

    for (int b = sg_id; b < (E >> 5); b += 8) {
        int i = (b << 5) + lane * 4;
        float4 v = vload4(0, xt + i) * inv_rms_x * (next_w ? vload4(0, next_w + i) : (float4)1.0f);
        store_q8_block4(v, lane, qa_bytes + (size_t)tok * qstride_bytes + (size_t)b * 40);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void quant_q8(
    __global const float *src, int ld_src,
    __global uchar *qa_bytes, int qstride_bytes,
    int n_tok, int K)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    __global const float *st = src + (size_t)tok * ld_src;
    __global uchar *qbase    = qa_bytes + (size_t)tok * qstride_bytes;

    const int nb = K >> 5;
    for (int b = sg_id; b < nb; b += 8) {
        int i = (b << 5) + lane * 4;
        store_q8_block4(vload4(0, st + i), lane, qbase + (size_t)b * 40);
    }
}

__kernel void short_conv_1d(
    __global const float *in, int ld_in,
    __global uchar *out_raw, int ld_out,
    __global float *conv_state,
    __global const float *conv_w,
    int n_tok, int E, int K, int out_f32)
{
    const int ch = (int)get_global_id(0);
    const int t0 = (int)get_group_id(1) * 16;
    if (ch >= E || t0 >= n_tok) return;

    __global half *out_h = (__global half *)out_raw;
    __global float *out_f = (__global float *)out_raw;
    __global float *st = conv_state;
    __global const float *w = conv_w + (size_t)ch * K;
    const int t_end = t0 + 16 < n_tok ? t0 + 16 : n_tok;

    if (K == 3) {
        const float w0 = w[0], w1 = w[1], w2 = w[2];
        float h0, h1;
        if (t0 == 0) {
            h0 = st[ch];
            h1 = st[E + ch];
        } else {
            __global const float *r0 = in + (size_t)(t0 - 2) * ld_in;
            __global const float *r1 = in + (size_t)(t0 - 1) * ld_in;
            h0 = r0[ch] * r0[2 * E + ch];
            h1 = r1[ch] * r1[2 * E + ch];
        }
        for (int t = t0; t < t_end; t++) {
            __global const float *row = in + (size_t)t * ld_in;
            float cur = row[ch] * row[2 * E + ch];
            float acc = fma(w2, cur, fma(w1, h1, w0 * h0));
            float val = row[E + ch] * acc;
            size_t oidx = (size_t)t * ld_out + ch;
            if (out_f32) out_f[oidx] = val; else out_h[oidx] = convert_half(val);
            h0 = h1;
            h1 = cur;
        }
        if (t_end == n_tok) {
            st[ch]     = h0;
            st[E + ch] = h1;
        }
        return;
    }

    float hist[16];
    for (int k = 0; k < K - 1; k++) {
        int past_t = t0 - ((K - 1) - k);
        if (past_t >= 0) {
            __global const float *pr = in + (size_t)past_t * ld_in;
            hist[k] = pr[ch] * pr[2 * E + ch];
        } else {
            hist[k] = st[(size_t)(past_t + K - 1) * E + ch];
        }
    }
    for (int t = t0; t < t_end; t++) {
        __global const float *row = in + (size_t)t * ld_in;
        float cur = row[ch] * row[2 * E + ch];
        float acc = 0.0f;
        for (int k = 0; k < K - 1; k++) acc = fma(w[k], hist[k], acc);
        acc = fma(w[K - 1], cur, acc);
        float val = row[E + ch] * acc;
        size_t oidx = (size_t)t * ld_out + ch;
        if (out_f32) out_f[oidx] = val; else out_h[oidx] = convert_half(val);
        for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
        hist[K - 2] = cur;
    }
    if (t_end == n_tok) {
        for (int k = 0; k < K - 1; k++) st[(size_t)k * E + ch] = hist[k];
    }
}

/* Fused Q/K per-head RMSNorm, Rotary Position Embedding (RoPE), and FP16 KV-Cache Store.
 * 8 subgroups in parallel across heads; hardware sub_group_reduce_add with 0 SLM barriers. */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void rmsnorm_to_f16(
    __global const float *x, int ldx,
    __global const float *w,
    __global half *dst, int ld_dst,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    __global const float *xt = x + (size_t)tok * ldx;
    __global half *dt        = dst + (size_t)tok * ld_dst;

    float sum = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        sum = fma(v.s0, v.s0, sum); sum = fma(v.s1, v.s1, sum);
        sum = fma(v.s2, v.s2, sum); sum = fma(v.s3, v.s3, sum);
        sum = fma(v.s4, v.s4, sum); sum = fma(v.s5, v.s5, sum);
        sum = fma(v.s6, v.s6, sum); sum = fma(v.s7, v.s7, sum);
    }
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_sum[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float s = slm_sum[lane];
        float total = sub_group_reduce_add(s);
        if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_rms = slm_sum[0];
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        float8 wv = vload8(0, w + i);
        float8 norm = v * inv_rms * wv;
        vstore8(convert_half8(norm), 0, dt + i);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void fused_add_rmsnorm_f16(
    __global float *x, int ldx,
    __global const float *res, int ld_res,
    __global const float *post_w,
    __global const float *next_w,
    __global half *dst, int ld_dst,
    int n_tok, int E, float eps, float out_scale)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    __global float *xt        = x   + (size_t)tok * ldx;
    __global const float *rt  = res + (size_t)tok * ld_res;
    __global half *dt         = dst + (size_t)tok * ld_dst;

    float inv_rms_res = 1.0f;
    if (post_w) {
        float sum_res = 0.0f;
        for (int i = lid * 8; i < E; i += 512) {
            float8 r = vload8(0, rt + i);
            sum_res = fma(r.s0, r.s0, sum_res); sum_res = fma(r.s1, r.s1, sum_res);
            sum_res = fma(r.s2, r.s2, sum_res); sum_res = fma(r.s3, r.s3, sum_res);
            sum_res = fma(r.s4, r.s4, sum_res); sum_res = fma(r.s5, r.s5, sum_res);
            sum_res = fma(r.s6, r.s6, sum_res); sum_res = fma(r.s7, r.s7, sum_res);
        }
        float sg_res = sub_group_reduce_add(sum_res);
        if (lane == 0) slm_sum[sg_id] = sg_res;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg_id == 0) {
            float s = slm_sum[lane];
            float total = sub_group_reduce_add(s);
            if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        inv_rms_res = slm_sum[0];
    }

    float sum_x = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        float8 r = vload8(0, rt + i);
        float8 new_v = post_w ? ((v + (r * inv_rms_res) * vload8(0, post_w + i)) * out_scale)
                              : ((v + r) * out_scale);
        vstore8(new_v, 0, xt + i);

        sum_x = fma(new_v.s0, new_v.s0, sum_x); sum_x = fma(new_v.s1, new_v.s1, sum_x);
        sum_x = fma(new_v.s2, new_v.s2, sum_x); sum_x = fma(new_v.s3, new_v.s3, sum_x);
        sum_x = fma(new_v.s4, new_v.s4, sum_x); sum_x = fma(new_v.s5, new_v.s5, sum_x);
        sum_x = fma(new_v.s6, new_v.s6, sum_x); sum_x = fma(new_v.s7, new_v.s7, sum_x);
    }
    float sg_x = sub_group_reduce_add(sum_x);
    if (lane == 0) slm_sum[sg_id] = sg_x;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float s = slm_sum[lane];
        float total = sub_group_reduce_add(s);
        if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_rms_x = slm_sum[0];

    for (int i = lid * 8; i < E; i += 512) {
        float8 new_v = vload8(0, xt + i);
        float8 nw = vload8(0, next_w + i);
        float8 norm = new_v * inv_rms_x * nw;
        vstore8(convert_half8(norm), 0, dt + i);
    }
}

__kernel void silu_mul_to_f16(
    __global const float *gate, int ld_gate,
    __global const float *up,   int ld_up,
    __global half *dst,         int ld_dst,
    int n_tok, int FF, int act_type)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    const int lid = (int)get_local_id(0);
    __global const float *gt = gate + (size_t)tok * ld_gate;
    __global const float *ut = up   + (size_t)tok * ld_up;
    __global half *dt        = dst  + (size_t)tok * ld_dst;

    for (int i = lid * 8; i < FF; i += 512) {
        float8 g = vload8(0, gt + i);
        float8 u = vload8(0, ut + i);
        vstore8(convert_half8(act_mul8(g, u, act_type)), 0, dt + i);
    }
}

__kernel void quant_to_f16(
    __global const float *src, int ld_src,
    __global half *dst, int ld_dst,
    int n_tok, int K)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    const int lid = (int)get_local_id(0);
    __global const float *st = src + (size_t)tok * ld_src;
    __global half *dt        = dst + (size_t)tok * ld_dst;

    for (int i = lid * 8; i < K; i += 512) {
        float8 v = vload8(0, st + i);
        vstore8(convert_half8(v), 0, dt + i);
    }
}

/* =========================================================================
 * Hardware Systolic XMX (DPAS) FlashAttention (16-Key Tiled)
 * Workgroup = 64 threads (8 sub-groups x 8 queries per sub-group = 64 queries/WG)
 * ========================================================================= */

__kernel void split_q_gate(
    __global const float * restrict src, int ld_src,
    __global float * restrict dst, int ld_dst,
    int n_tok, int H, int D)
{
    const int th = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (th >= n_tok * H) return;
    const int t = th / H;
    const int h = th - t * H;
    __global const float *sp = src + (size_t)t * ld_src + (size_t)h * 2 * D;
    __global float *dp = dst + (size_t)t * ld_dst + (size_t)h * D;
    for (int d = lid * 8; d < D; d += 512)
        vstore8(vload8(0, sp + d), 0, dp + d);
}

/* Compute GDN decay = exp(softplus(alpha_w * ha + ssm_dt) * ssm_a) and beta = sigmoid(beta_w * ha).
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: (H_v, n_tok, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_prep_alpha_beta(
    __global const half * restrict ha, int ld_ha,
    __global const float * restrict alpha_w,
    __global const float * restrict beta_w,
    __global const float * restrict ssm_dt,
    __global const float * restrict ssm_a,
    __global float * restrict decay_out,
    __global float * restrict beta_out,
    int n_tok, int E, int H_v)
{
    __local float sa[8], sb[8];
    const int hv = (int)get_group_id(0);
    const int t  = (int)get_group_id(1);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid = sg * 8 + lane;
    if (hv >= H_v || t >= n_tok) return;

    __global const half  *xt = ha + (size_t)t * ld_ha;
    __global const float *aw = alpha_w + (size_t)hv * E;
    __global const float *bw = beta_w  + (size_t)hv * E;
    float acc_a = 0.0f, acc_b = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 xv = convert_float8(vload8(0, xt + i));
        float8 a8 = vload8(0, aw + i) * xv;
        float8 b8 = vload8(0, bw + i) * xv;
        acc_a += a8.s0 + a8.s1 + a8.s2 + a8.s3 + a8.s4 + a8.s5 + a8.s6 + a8.s7;
        acc_b += b8.s0 + b8.s1 + b8.s2 + b8.s3 + b8.s4 + b8.s5 + b8.s6 + b8.s7;
    }
    float sg_a = sub_group_reduce_add(acc_a);
    float sg_b = sub_group_reduce_add(acc_b);
    if (lane == 0) { sa[sg] = sg_a; sb[sg] = sg_b; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float ta = sub_group_reduce_add(sa[lane]);
        float tb = sub_group_reduce_add(sb[lane]);
        if (lane == 0) {
            float ab = ta + ssm_dt[hv];
            float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
            decay_out[(size_t)t * H_v + hv] = native_exp(sp * ssm_a[hv]);
            beta_out [(size_t)t * H_v + hv] = native_recip(1.0f + native_exp(-tb));
        }
    }
}

__kernel void gdn_prep_beta_alpha_proj(
    __global const float * restrict ba,
    __global const float * restrict ssm_dt,
    __global const float * restrict ssm_a,
    __global float * restrict decay_out,
    __global float * restrict beta_out,
    int n_tok, int H_v)
{
    const int idx = (int)get_global_id(0);
    if (idx >= n_tok * H_v) return;
    const int t  = idx / H_v;
    const int hv = idx - t * H_v;
    __global const float *row = ba + (size_t)t * (2 * H_v);
    beta_out[(size_t)t * H_v + hv] = native_recip(1.0f + native_exp(-row[hv]));
    float ab = row[H_v + hv] + ssm_dt[hv];
    float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
    decay_out[(size_t)t * H_v + hv] = native_exp(sp * ssm_a[hv]);
}

/* Compute GDN decay and beta directly from Q8-quantized RMSNorm output qa_bytes.
 * Tile: 8 tokens x 16 heads per WG (2 heads per subgroup) with double-buffered SLM float cache
 * and in-register subgroup reductions (zero final barriers).
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: ((n_tok + 7) / 8, (H_v + 15) / 16, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_prep_alpha_beta_q8(
    __global const uchar * restrict qa_bytes, int qstride_bytes,
    __global const float * restrict alpha_w,
    __global const float * restrict beta_w,
    __global const float * restrict ssm_dt,
    __global const float * restrict ssm_a,
    __global float * restrict decay_out,
    __global float * restrict beta_out,
    int n_tok, int E, int H_v)
{
    __local half xs[2][8][256];
    const int tb = (int)get_group_id(0) * 8;
    const int hb = (int)get_group_id(1) * 16;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    if (tb >= n_tok || hb >= H_v) return;

    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;
    const int nb  = E >> 5;
    const int hv0 = hb + sg;
    const int hv1 = hv0 + 8;
    const int v0  = (hv0 < H_v);
    const int v1  = (hv1 < H_v);

    float acc_a0[8], acc_b0[8], acc_a1[8], acc_b1[8];
    for (int k = 0; k < 8; k++) {
        acc_a0[k] = 0.0f; acc_b0[k] = 0.0f;
        acc_a1[k] = 0.0f; acc_b1[k] = 0.0f;
    }

    /* Prologue: load first 8 Q8 blocks (256 elems) into xs[0] */
    {
        const int bk0 = nb < 8 ? nb : 8;
        if (sg < bk0) {
            for (int k = 0; k < nbt; k++) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + k) * qstride_bytes + (size_t)sg * 40;
                float da = *(__global const float *)ab;
                ushort2 pq = vload2(0, (__global const ushort *)(ab + 6 + lane * 4));
                float4 fv4 = convert_float4(as_char4(pq)) * da;
                vstore4(convert_half4(fv4), 0, &xs[0][k][sg * 32 + lane * 4]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int bi = 0;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        const int next_b0 = b0 + 8;
        const int next_bi = bi ^ 1;
        if (next_b0 < nb) {
            const int nbk = nb - next_b0 < 8 ? nb - next_b0 : 8;
            if (sg < nbk) {
                for (int k = 0; k < nbt; k++) {
                    __global const uchar *ab = qa_bytes + (size_t)(tb + k) * qstride_bytes + (size_t)(next_b0 + sg) * 40;
                    float da = *(__global const float *)ab;
                    ushort2 pq = vload2(0, (__global const ushort *)(ab + 6 + lane * 4));
                    float4 fv4 = convert_float4(as_char4(pq)) * da;
                    vstore4(convert_half4(fv4), 0, &xs[next_bi][k][sg * 32 + lane * 4]);
                }
            }
        }

        for (int blk = 0; blk < bk; blk++) {
            const int elem = (b0 + blk) * 32 + lane * 4;
            float4 aw0 = v0 ? vload4(0, alpha_w + (size_t)hv0 * E + elem) : (float4)0.0f;
            float4 bw0 = v0 ? vload4(0, beta_w  + (size_t)hv0 * E + elem) : (float4)0.0f;
            float4 aw1 = v1 ? vload4(0, alpha_w + (size_t)hv1 * E + elem) : (float4)0.0f;
            float4 bw1 = v1 ? vload4(0, beta_w  + (size_t)hv1 * E + elem) : (float4)0.0f;
            for (int k = 0; k < nbt; k++) {
                float4 xv = convert_float4(vload4(0, &xs[bi][k][blk * 32 + lane * 4]));
                acc_a0[k] += dot(aw0, xv);
                acc_b0[k] += dot(bw0, xv);
                acc_a1[k] += dot(aw1, xv);
                acc_b1[k] += dot(bw1, xv);
            }
        }

        if (next_b0 < nb) barrier(CLK_LOCAL_MEM_FENCE);
        bi = next_bi;
    }

    if (v0) {
        const float dt0 = ssm_dt[hv0];
        const float sa0 = ssm_a[hv0];
        for (int k = 0; k < nbt; k++) {
            float ta = sub_group_reduce_add(acc_a0[k]);
            float tb_s = sub_group_reduce_add(acc_b0[k]);
            if (lane == 0) {
                float ab = ta + dt0;
                float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
                decay_out[(size_t)(tb + k) * H_v + hv0] = native_exp(sp * sa0);
                beta_out [(size_t)(tb + k) * H_v + hv0] = native_recip(1.0f + native_exp(-tb_s));
            }
        }
    }
    if (v1) {
        const float dt1 = ssm_dt[hv1];
        const float sa1 = ssm_a[hv1];
        for (int k = 0; k < nbt; k++) {
            float ta = sub_group_reduce_add(acc_a1[k]);
            float tb_s = sub_group_reduce_add(acc_b1[k]);
            if (lane == 0) {
                float ab = ta + dt1;
                float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
                decay_out[(size_t)(tb + k) * H_v + hv1] = native_exp(sp * sa1);
                beta_out [(size_t)(tb + k) * H_v + hv1] = native_recip(1.0f + native_exp(-tb_s));
            }
        }
    }
}

/* Depthwise causal conv1d + SiLU on qkv_raw [n_tok, C] in-place, updating conv_state [(K-1)*C].
 * Group: (64, 1, 1). Grid: ((C + 63)/64, 1, 1). */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gdn_conv_silu(
    __global float * restrict qkv, int ld_qkv,
    __global float * restrict conv_state,
    __global const float * restrict conv_wt,
    int n_tok, int C, int K)
{
    const int ch = (int)get_global_id(0);
    if (ch >= C) return;

    if (K == 4) {
        const float w0 = conv_wt[ch];
        const float w1 = conv_wt[(size_t)C + ch];
        const float w2 = conv_wt[(size_t)2 * C + ch];
        const float w3 = conv_wt[(size_t)3 * C + ch];
        float h0 = conv_state[ch];
        float h1 = conv_state[(size_t)C + ch];
        float h2 = conv_state[(size_t)2 * C + ch];
        __global float *qp = qkv + ch;
        int t = 0;
        for (; t + 3 < n_tok; t += 4) {
            float c0 = qp[(size_t)t * ld_qkv];
            float c1 = qp[(size_t)(t + 1) * ld_qkv];
            float c2 = qp[(size_t)(t + 2) * ld_qkv];
            float c3 = qp[(size_t)(t + 3) * ld_qkv];
            float a0 = fma(h0, w0, fma(h1, w1, fma(h2, w2, c0 * w3)));
            float a1 = fma(h1, w0, fma(h2, w1, fma(c0, w2, c1 * w3)));
            float a2 = fma(h2, w0, fma(c0, w1, fma(c1, w2, c2 * w3)));
            float a3 = fma(c0, w0, fma(c1, w1, fma(c2, w2, c3 * w3)));
            qp[(size_t)t * ld_qkv]       = a0 * native_recip(1.0f + native_exp(-a0));
            qp[(size_t)(t + 1) * ld_qkv] = a1 * native_recip(1.0f + native_exp(-a1));
            qp[(size_t)(t + 2) * ld_qkv] = a2 * native_recip(1.0f + native_exp(-a2));
            qp[(size_t)(t + 3) * ld_qkv] = a3 * native_recip(1.0f + native_exp(-a3));
            h0 = c1; h1 = c2; h2 = c3;
        }
        for (; t < n_tok; t++) {
            float cur = qp[(size_t)t * ld_qkv];
            float acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, cur * w3)));
            qp[(size_t)t * ld_qkv] = acc * native_recip(1.0f + native_exp(-acc));
            h0 = h1; h1 = h2; h2 = cur;
        }
        conv_state[ch]               = h0;
        conv_state[(size_t)C + ch]   = h1;
        conv_state[(size_t)2 * C + ch] = h2;
        return;
    }

    float h[8], w[8];
    for (int k = 0; k < K; k++) w[k] = conv_wt[(size_t)k * C + ch];
    for (int k = 0; k < K - 1; k++) h[k] = conv_state[(size_t)k * C + ch];

    for (int t = 0; t < n_tok; t++) {
        float cur = qkv[(size_t)t * ld_qkv + ch];
        float acc = 0.0f;
        for (int k = 0; k < K - 1; k++) acc = fma(h[k], w[k], acc);
        acc = fma(cur, w[K - 1], acc);
        qkv[(size_t)t * ld_qkv + ch] = acc * native_recip(1.0f + native_exp(-acc));
        for (int k = 0; k < K - 2; k++) h[k] = h[k + 1];
        if (K >= 2) h[K - 2] = cur;
    }
    for (int k = 0; k < K - 1; k++) conv_state[(size_t)k * C + ch] = h[k];
}

/* L2 normalize Q and K heads in-place, scaling Q by q_scale (1/sqrt(S)).
 * qkv layout per token: [Q: H_k*S | K: H_k*S | V: H_v*S].
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: ((n_tok * 2 * H_k + 7)/8, 1, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_l2_norm_qk(
    __global float * restrict qkv, int ld_qkv,
    int n_tok, int H_k, int S, float eps, float q_scale)
{
    const int idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    const int total = n_tok * 2 * H_k;
    if (idx >= total) return;
    const int lane = get_sub_group_local_id();
    const int t = idx / (2 * H_k);
    const int hk2 = idx - t * (2 * H_k);
    const int is_q = hk2 < H_k;
    __global float *vec = qkv + (size_t)t * ld_qkv + (size_t)hk2 * S;

    if (S == 128) {
        float8 v0 = vload8(0, vec + lane * 8);
        float8 v1 = vload8(0, vec + 64 + lane * 8);
        float8 s8 = v0 * v0 + v1 * v1;
        float sum = s8.s0 + s8.s1 + s8.s2 + s8.s3 + s8.s4 + s8.s5 + s8.s6 + s8.s7;
        float inv = rsqrt(sub_group_reduce_add(sum) + eps) * (is_q ? q_scale : 1.0f);
        vstore8(v0 * inv, 0, vec + lane * 8);
        vstore8(v1 * inv, 0, vec + 64 + lane * 8);
        return;
    }
    float sum = 0.0f;
    for (int i = lane * 8; i < S; i += 64) {
        float8 v = vload8(0, vec + i);
        v *= v;
        sum += v.s0 + v.s1 + v.s2 + v.s3 + v.s4 + v.s5 + v.s6 + v.s7;
    }
    float inv = rsqrt(sub_group_reduce_add(sum) + eps) * (is_q ? q_scale : 1.0f);
    for (int i = lane * 8; i < S; i += 64)
        vstore8(vload8(0, vec + i) * inv, 0, vec + i);
}

/* Register-resident Gated DeltaNet state recurrence.
 * State M: [H_v, S, S] floats (row j has S cols; lane l owns cols l, l+8, ..., l+(nc-1)*8).
 * q_in already scaled by q_scale. Grid: (H_v * ((S + 7) / 8), 1, 1), Group: (64, 1, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_recurrence(
    __global const float * restrict q_in, int ld_q,
    __global const float * restrict k_in, int ld_k,
    __global const float * restrict v_in, int ld_v,
    __global const float * restrict decay,
    __global const float * restrict beta,
    __global float * restrict state,
    __global float * restrict out, int ld_out,
    int n_tok, int H_k, int H_v, int S)
{
    __local float k_slm[256];
    __local float q_slm[256];

    const int n_rb = (S + 7) >> 3;
    const int wg   = (int)get_group_id(0);
    const int hv   = wg / n_rb;
    const int j    = (wg - hv * n_rb) * 8 + get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid  = get_sub_group_id() * 8 + lane;
    if (hv >= H_v) return;

    const int hk = hv % H_k;
    const int nc = S >> 3; /* <= 16 for S <= 128 */
    const int valid_row = (j < S);
    __global float *s_ptr = state + ((size_t)hv * S + (valid_row ? j : 0)) * S;

    float m[16];
    if (valid_row) {
        for (int c = 0; c < nc; c++) m[c] = s_ptr[c * 8 + lane];
    }

    for (int t = 0; t < n_tok; t++) {
        __global const float *kt = k_in + (size_t)t * ld_k + (size_t)hk * S;
        __global const float *qt = q_in + (size_t)t * ld_q + (size_t)hk * S;
        for (int i = lid; i < S; i += 64) {
            k_slm[i] = kt[i];
            q_slm[i] = qt[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (valid_row) {
            const float dec = decay[(size_t)t * H_v + hv];
            const float bet = beta [(size_t)t * H_v + hv];
            const float vj  = v_in[(size_t)t * ld_v + (size_t)hv * S + j];

            float mk = 0.0f;
            for (int c = 0; c < nc; c++) mk = fma(m[c], k_slm[c * 8 + lane], mk);
            mk = sub_group_reduce_add(mk);

            float dj = (vj - dec * mk) * bet;
            float oq = 0.0f;
            for (int c = 0; c < nc; c++) {
                float kv = k_slm[c * 8 + lane];
                float r  = fma(dec, m[c], dj * kv);
                m[c] = r;
                oq = fma(r, q_slm[c * 8 + lane], oq);
            }
            oq = sub_group_reduce_add(oq);
            if (lane == 0) out[(size_t)t * ld_out + (size_t)hv * S + j] = oq;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (valid_row) {
        for (int c = 0; c < nc; c++) s_ptr[c * 8 + lane] = m[c];
    }
}

/* Gated per-head RMSNorm: dst = rmsnorm(o, ssm_norm, eps) * silu(z).
 * Writes FP16 to ha (if non-NULL), FP32 to out_f32 (if non-NULL), and/or Q8_0 to qa_bytes (if non-NULL).
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: ((n_tok * H_v + 7)/8, 1, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_norm_gate(
    __global const float * restrict o, int ld_o,
    __global const float * restrict z, int ld_z,
    __global const float * restrict nw,
    __global half * restrict ha, int ld_ha,
    __global float * restrict out_f32, int ld_f32,
    __global uchar * restrict qa_bytes, int qstride_bytes,
    int n_tok, int H_v, int S, float eps, int use_sigmoid)
{
    const int idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    if (idx >= n_tok * H_v) return;
    const int lane = get_sub_group_local_id();
    const int t  = idx / H_v;
    const int hv = idx - t * H_v;
    __global const float *op = o + (size_t)t * ld_o + (size_t)hv * S;
    __global const float *zp = z + (size_t)t * ld_z + (size_t)hv * S;
    __global half  *hp = ha       ? (ha       + (size_t)t * ld_ha  + (size_t)hv * S) : 0;
    __global float *fp = out_f32  ? (out_f32  + (size_t)t * ld_f32 + (size_t)hv * S) : 0;
    __global uchar *qp = qa_bytes ? (qa_bytes + (size_t)t * qstride_bytes + (size_t)((hv * S) >> 5) * 40) : 0;

    if (S == 128) {
        float4 o0 = vload4(0, op + 0  + lane * 4);
        float4 o1 = vload4(0, op + 32 + lane * 4);
        float4 o2 = vload4(0, op + 64 + lane * 4);
        float4 o3 = vload4(0, op + 96 + lane * 4);
        float sum = dot(o0, o0) + dot(o1, o1) + dot(o2, o2) + dot(o3, o3);
        float inv = rsqrt(sub_group_reduce_add(sum) / 128.0f + eps);
#define GDN_NG_EMIT4(b_idx, ov) do { \
    const int off = ((b_idx) << 5) + lane * 4; \
    float4 zv = vload4(0, zp + off); \
    float4 g = native_recip(1.0f + native_exp(-zv)); \
    if (!use_sigmoid) g *= zv; \
    float4 res = ((ov) * inv) * vload4(0, nw + off) * g; \
    if (qp) store_q8_block4(res, lane, qp + (size_t)(b_idx) * 40); \
    if (hp) vstore4(convert_half4(res), 0, hp + off); \
    if (fp) vstore4(res, 0, fp + off); \
} while (0)
        GDN_NG_EMIT4(0, o0);
        GDN_NG_EMIT4(1, o1);
        GDN_NG_EMIT4(2, o2);
        GDN_NG_EMIT4(3, o3);
#undef GDN_NG_EMIT4
        return;
    }

    float sum = 0.0f;
    for (int i = lane * 8; i < S; i += 64) {
        float8 v = vload8(0, op + i);
        v *= v;
        sum += v.s0 + v.s1 + v.s2 + v.s3 + v.s4 + v.s5 + v.s6 + v.s7;
    }
    float inv = rsqrt(sub_group_reduce_add(sum) / (float)S + eps);

    if (qp) {
        const int nb = S >> 5;
        for (int b = 0; b < nb; b++) {
            const int off = (b << 5) + lane * 4;
            float4 ov = (vload4(0, op + off) * inv) * vload4(0, nw + off);
            float4 zv = vload4(0, zp + off);
            float4 g = native_recip(1.0f + native_exp(-zv));
            if (!use_sigmoid) g *= zv;
            float4 res = ov * g;
            store_q8_block4(res, lane, qp + (size_t)b * 40);
            if (hp) vstore4(convert_half4(res), 0, hp + off);
            if (fp) vstore4(res, 0, fp + off);
        }
    } else {
        for (int i = lane * 8; i < S; i += 64) {
            float8 ov = (vload8(0, op + i) * inv) * vload8(0, nw + i);
            float8 zv = vload8(0, zp + i);
            float8 g = native_recip(1.0f + native_exp(-zv));
            if (!use_sigmoid) g *= zv;
            float8 res = ov * g;
            if (hp) vstore8(convert_half8(res), 0, hp + i);
            if (fp) vstore8(res, 0, fp + i);
        }
    }
}


__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_recurrence_v2(
    __global const float * restrict q_in, int ld_q,
    __global const float * restrict k_in, int ld_k,
    __global const float * restrict v_in, int ld_v,
    __global const float * restrict decay,
    __global const float * restrict beta,
    __global float * restrict state,
    __global float * restrict out, int ld_out,
    int n_tok, int H_k, int H_v, int S)
{
    __local float q_slm[8][128];
    __local float k_slm[8][128];
    __local float d_slm[8];
    __local float b_slm[8];
    __local float v_slm[8][16];
    __local float o_slm[8][16];

    const int gid    = (int)get_group_id(0);
    const int sg_id  = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int lid    = sg_id * 8 + lane;

    if (S == 128) {
        const int hv    = gid >> 3;
        if (hv >= H_v) return;
        const int r_blk = gid & 7;
        const int hk    = hv % H_k;
        const int r0    = r_blk * 16 + sg_id;
        const int r1    = r0 + 8;

        __global float *st_row0 = state + ((size_t)hv * 128 + r0) * 128;
        __global float *st_row1 = state + ((size_t)hv * 128 + r1) * 128;
        float8 s0a = as_float8(intel_sub_group_block_read8((const __global uint *)st_row0));
        float8 s1a = as_float8(intel_sub_group_block_read8((const __global uint *)(st_row0 + 64)));
        float8 s0b = as_float8(intel_sub_group_block_read8((const __global uint *)st_row1));
        float8 s1b = as_float8(intel_sub_group_block_read8((const __global uint *)(st_row1 + 64)));

        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int bk = n_tok - t0 < 8 ? n_tok - t0 : 8;
            if (sg_id < bk) {
                int t = t0 + sg_id;
                const __global uint *qp = (const __global uint *)(q_in + (size_t)t * ld_q + (size_t)hk * 128);
                const __global uint *kp = (const __global uint *)(k_in + (size_t)t * ld_k + (size_t)hk * 128);
                intel_sub_group_block_write8((__local uint *)&q_slm[sg_id][0],  intel_sub_group_block_read8(qp));
                intel_sub_group_block_write8((__local uint *)&q_slm[sg_id][64], intel_sub_group_block_read8(qp + 64));
                intel_sub_group_block_write8((__local uint *)&k_slm[sg_id][0],  intel_sub_group_block_read8(kp));
                intel_sub_group_block_write8((__local uint *)&k_slm[sg_id][64], intel_sub_group_block_read8(kp + 64));
                const __global float *vp = v_in + (size_t)t * ld_v + (size_t)hv * 128 + (size_t)r_blk * 16;
                v_slm[sg_id][lane]     = vp[lane];
                v_slm[sg_id][lane + 8] = vp[lane + 8];
                if (lane == 0) {
                    d_slm[sg_id] = decay[(size_t)t * H_v + hv];
                    b_slm[sg_id] = beta[(size_t)t * H_v + hv];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#define GDN_V2_STEP(ti) do { \
    float8 kv0 = as_float8(intel_sub_group_block_read8((const __local uint *)&k_slm[(ti)][0])); \
    float8 kv1 = as_float8(intel_sub_group_block_read8((const __local uint *)&k_slm[(ti)][64])); \
    float8 mka8 = fma(s0a, kv0, s1a * kv1); \
    float8 mkb8 = fma(s0b, kv0, s1b * kv1); \
    float mka = sub_group_reduce_add(mka8.s0 + mka8.s1 + mka8.s2 + mka8.s3 + mka8.s4 + mka8.s5 + mka8.s6 + mka8.s7); \
    float mkb = sub_group_reduce_add(mkb8.s0 + mkb8.s1 + mkb8.s2 + mkb8.s3 + mkb8.s4 + mkb8.s5 + mkb8.s6 + mkb8.s7); \
    float dec = d_slm[(ti)]; \
    float bet = b_slm[(ti)]; \
    float dja = (v_slm[(ti)][sg_id]     - dec * mka) * bet; \
    float djb = (v_slm[(ti)][sg_id + 8] - dec * mkb) * bet; \
    s0a = fma(dec, s0a, dja * kv0); \
    s1a = fma(dec, s1a, dja * kv1); \
    s0b = fma(dec, s0b, djb * kv0); \
    s1b = fma(dec, s1b, djb * kv1); \
    float8 qv0 = as_float8(intel_sub_group_block_read8((const __local uint *)&q_slm[(ti)][0])); \
    float8 qv1 = as_float8(intel_sub_group_block_read8((const __local uint *)&q_slm[(ti)][64])); \
    float8 oqa8 = fma(s0a, qv0, s1a * qv1); \
    float8 oqb8 = fma(s0b, qv0, s1b * qv1); \
    float oqa = sub_group_reduce_add(oqa8.s0 + oqa8.s1 + oqa8.s2 + oqa8.s3 + oqa8.s4 + oqa8.s5 + oqa8.s6 + oqa8.s7); \
    float oqb = sub_group_reduce_add(oqb8.s0 + oqb8.s1 + oqb8.s2 + oqb8.s3 + oqb8.s4 + oqb8.s5 + oqb8.s6 + oqb8.s7); \
    if (lane == 0) { \
        o_slm[(ti)][sg_id]     = oqa; \
        o_slm[(ti)][sg_id + 8] = oqb; \
    } \
} while (0)
            if (bk == 8) {
                for (int ti = 0; ti < 8; ti++) GDN_V2_STEP(ti);
            } else {
                for (int ti = 0; ti < bk; ti++) GDN_V2_STEP(ti);
            }
#undef GDN_V2_STEP
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg_id < bk) {
                int t = t0 + sg_id;
                __global float *op = out + (size_t)t * ld_out + (size_t)hv * 128 + (size_t)r_blk * 16;
                op[lane]     = o_slm[sg_id][lane];
                op[lane + 8] = o_slm[sg_id][lane + 8];
            }
            if (t0 + 8 < n_tok) barrier(CLK_LOCAL_MEM_FENCE);
        }
        intel_sub_group_block_write8((__global uint *)st_row0,        as_uint8(s0a));
        intel_sub_group_block_write8((__global uint *)(st_row0 + 64), as_uint8(s1a));
        intel_sub_group_block_write8((__global uint *)st_row1,        as_uint8(s0b));
        intel_sub_group_block_write8((__global uint *)(st_row1 + 64), as_uint8(s1b));
        return;
    }

    const int rb_per_hv = (S + 7) >> 3;
    const int hv     = gid / rb_per_hv;
    if (hv >= H_v) return;
    const int r_blk  = gid - hv * rb_per_hv;
    const int hk     = hv % H_k;
    const int r      = r_blk * 8 + sg_id;

    __local float *q_s = &q_slm[0][0];
    __local float *k_s = &k_slm[0][0];
    for (int t = 0; t < n_tok; t++) {
        for (int i = lid; i < S; i += 64) {
            q_s[i] = q_in[(size_t)t * ld_q + (size_t)hk * S + i];
            k_s[i] = k_in[(size_t)t * ld_k + (size_t)hk * S + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < S) {
            __global float *row = state + ((size_t)hv * S + r) * S;
            float dec = decay[(size_t)t * H_v + hv];
            float bet = beta[(size_t)t * H_v + hv];
            float mk = 0.0f;
            for (int i = lane; i < S; i += 8) mk = fma(row[i], k_s[i], mk);
            mk = sub_group_reduce_add(mk);
            float dj = (v_in[(size_t)t * ld_v + (size_t)hv * S + r] - dec * mk) * bet;
            float oq = 0.0f;
            for (int i = lane; i < S; i += 8) {
                float rv = fma(dec, row[i], dj * k_s[i]);
                row[i] = rv;
                oq = fma(rv, q_s[i], oq);
            }
            oq = sub_group_reduce_add(oq);
            if (lane == 0) out[(size_t)t * ld_out + (size_t)hv * S + r] = oq;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/* ============================================================================
 * Wide XMX FlashAttention Kernels (D = 256 and D = 512, arbitrary GQA = H/KV)
 * ============================================================================ */


__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q6_k_q8(__global const uint *wqs, __global const ushort *wd,
                           __global const char *qa, __global float *y, int nb, int rows) {
    const size_t group = get_group_id(0) * 8 + get_sub_group_id();
    const size_t row = group * 8 + get_sub_group_local_id();
    if (group * 8 >= (size_t)rows) return;
    const int nb_k = nb / 8;
    wqs += group * nb * 64;
    wd += group * nb_k * 72;
    float sum = 0.0f;
    for (int kb = 0; kb < nb_k; kb++) {
        const float d = (float)as_half(intel_sub_group_block_read_us(wd + kb * 72));
        for (int sb = 0; sb < 8; sb++) {
            const int b = kb * 8 + sb;
            __global const char *ab = qa + (size_t)b * 40;
            const float da = *(__global const float *)ab;
            const uint4 lo = intel_sub_group_block_read4(wqs + (size_t)b * 64);
            const uint4 hi = intel_sub_group_block_read4(wqs + (size_t)b * 64 + 32);
            const ushort scales = intel_sub_group_block_read_us(wd + kb * 72 + 8 + sb * 8);
            const uint8 a = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
            const int low = dot_s8x16(lo, a.lo);
            const int high = dot_s8x16(hi, a.hi);
            const float weight_lo = d * (float)(char)(scales & 255u);
            const float weight_hi = d * (float)(char)(scales >> 8);
            sum = fma((float)low, weight_lo * da, sum);
            sum = fma((float)high, weight_hi * da, sum);
        }
    }
    if (row < (size_t)rows) y[row] = sum;
}

/* Compact Q6_K keeps GGUF bits, transposed in eight-row groups for block reads. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q6_k_compact(__global const uint *wqs, __global const ushort *wd,
                                __global const char *qa, __global float *y, int nb, int rows) {
    const size_t group = get_group_id(0) * 8 + get_sub_group_id();
    const size_t row = group * 8 + get_sub_group_local_id();
    if (group * 8 >= (size_t)rows) return;
    const int nb_k = nb / 8;
    wqs += group * nb_k * 384;
    wd += group * nb_k * 72;
    float sum = 0.0f;
    for (int kb = 0; kb < nb_k; kb++) {
        const float d = (float)as_half(intel_sub_group_block_read_us(wd + kb * 72));
        for (int sb = 0; sb < 8; sb++) {
            const int half_block = sb / 4;
            const int part = sb % 4;
            __global const uint *bits = wqs + kb * 384;
            const uint8 ql = intel_sub_group_block_read8(bits + (half_block * 16 + (part & 1) * 8) * 8);
            const uint8 qh = intel_sub_group_block_read8(bits + (32 + half_block * 8) * 8);
            const uint8 signed_q = (((ql >> (part / 2 * 4)) & 0x0f0f0f0fu) |
                                    (((qh >> (part * 2)) & 0x03030303u) << 4)) ^ 0x20202020u;
            const uint8 weights = signed_q | (((signed_q & 0x20202020u) << 1) | ((signed_q & 0x20202020u) << 2));
            __global const char *ab = qa + (size_t)(kb * 8 + sb) * 40;
            const float da = *(__global const float *)ab;
            const uint8 a = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
            const ushort scales = intel_sub_group_block_read_us(wd + kb * 72 + 8 + sb * 8);
            sum = fma((float)dot_s8x16(weights.lo, a.lo), (d * (float)(char)(scales & 255u)) * da, sum);
            sum = fma((float)dot_s8x16(weights.hi, a.hi), (d * (float)(char)(scales >> 8)) * da, sum);
        }
    }
    if (row < (size_t)rows) y[row] = sum;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q6_k_two_rows(__global const uint *wqs, __global const ushort *wd,
                                 __global const char *qa, __global float *y, int nb, int rows) {
    const size_t group = (get_group_id(0) * 8 + get_sub_group_id()) * 2;
    const size_t row = group * 8 + get_sub_group_local_id();
    if (group * 8 >= (size_t)rows) return;
    const int nb_k = nb / 8;
    float sum[2] = { 0.0f, 0.0f };
    for (int kb = 0; kb < nb_k; kb++) {
        float d[2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const size_t g = (group + i) * 8 < (size_t)rows ? group + i : group;
            d[i] = (float)as_half(intel_sub_group_block_read_us(wd + (g * nb_k + kb) * 72));
        }
        for (int sb = 0; sb < 8; sb++) {
            const int b = kb * 8 + sb;
            __global const char *ab = qa + (size_t)b * 40;
            const float da = *(__global const float *)ab;
            const uint8 a = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const size_t g = (group + i) * 8 < (size_t)rows ? group + i : group;
                __global const uint *bits = wqs + (g * nb + b) * 64;
                const uint4 lo = intel_sub_group_block_read4(bits);
                const uint4 hi = intel_sub_group_block_read4(bits + 32);
                const ushort scales = intel_sub_group_block_read_us(wd + (g * nb_k + kb) * 72 + 8 + sb * 8);
                sum[i] = fma((float)dot_s8x16(lo, a.lo), (d[i] * (float)(char)(scales & 255u)) * da, sum[i]);
                sum[i] = fma((float)dot_s8x16(hi, a.hi), (d[i] * (float)(char)(scales >> 8)) * da, sum[i]);
            }
        }
    }
    if (row < (size_t)rows) y[row] = sum[0];
    if (row + 8 < (size_t)rows) y[row + 8] = sum[1];
}

/* Q6_K (8-row repacked int8 wqs + 72 u16 wd per 256-blk) x FP16 XMX kernel: 256 rows x 64 tokens per WG. */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void rmsnorm_to_f32(
    __global const float *x, int ldx,
    __global const float *w,
    __global float *dst, int ld_dst,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    __global const float *xt = x + (size_t)tok * ldx;
    __global float *dt       = dst + (size_t)tok * ld_dst;

    float sum = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        sum = fma(v.s0, v.s0, sum); sum = fma(v.s1, v.s1, sum);
        sum = fma(v.s2, v.s2, sum); sum = fma(v.s3, v.s3, sum);
        sum = fma(v.s4, v.s4, sum); sum = fma(v.s5, v.s5, sum);
        sum = fma(v.s6, v.s6, sum); sum = fma(v.s7, v.s7, sum);
    }
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_sum[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float total = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = 1.0f / sqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_rms = slm_sum[0];
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        float8 wv = vload8(0, w + i);
        vstore8((v * inv_rms) * wv, 0, dt + i);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void fused_add_rmsnorm_f32(
    __global float *x, int ldx,
    __global const float *res, int ld_res,
    __global const float *post_w,
    __global const float *next_w,
    __global float *dst, int ld_dst,
    int n_tok, int E, float eps, float out_scale)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    __global float *xt       = x   + (size_t)tok * ldx;
    __global const float *rt = res + (size_t)tok * ld_res;
    __global float *dt       = dst + (size_t)tok * ld_dst;

    float inv_rms_res = 1.0f;
    if (post_w) {
        float sum_res = 0.0f;
        for (int i = lid * 8; i < E; i += 512) {
            float8 r = vload8(0, rt + i);
            sum_res = fma(r.s0, r.s0, sum_res); sum_res = fma(r.s1, r.s1, sum_res);
            sum_res = fma(r.s2, r.s2, sum_res); sum_res = fma(r.s3, r.s3, sum_res);
            sum_res = fma(r.s4, r.s4, sum_res); sum_res = fma(r.s5, r.s5, sum_res);
            sum_res = fma(r.s6, r.s6, sum_res); sum_res = fma(r.s7, r.s7, sum_res);
        }
        float sg_res = sub_group_reduce_add(sum_res);
        if (lane == 0) slm_sum[sg_id] = sg_res;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_id == 0) {
            float total = sub_group_reduce_add(slm_sum[lane]);
            if (lane == 0) slm_sum[0] = 1.0f / sqrt(total / (float)E + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        inv_rms_res = slm_sum[0];
    }

    float sum_x = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        float8 r = vload8(0, rt + i);
        float8 new_v = post_w ? ((v + (r * inv_rms_res) * vload8(0, post_w + i)) * out_scale)
                              : ((v + r) * out_scale);
        vstore8(new_v, 0, xt + i);
        sum_x = fma(new_v.s0, new_v.s0, sum_x); sum_x = fma(new_v.s1, new_v.s1, sum_x);
        sum_x = fma(new_v.s2, new_v.s2, sum_x); sum_x = fma(new_v.s3, new_v.s3, sum_x);
        sum_x = fma(new_v.s4, new_v.s4, sum_x); sum_x = fma(new_v.s5, new_v.s5, sum_x);
        sum_x = fma(new_v.s6, new_v.s6, sum_x); sum_x = fma(new_v.s7, new_v.s7, sum_x);
    }
    float sg_x = sub_group_reduce_add(sum_x);
    if (lane == 0) slm_sum[sg_id] = sg_x;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float total = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = 1.0f / sqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_rms_x = slm_sum[0];
    for (int i = lid * 8; i < E; i += 512) {
        float8 new_v = vload8(0, xt + i);
        float8 nw = vload8(0, next_w + i);
        vstore8((new_v * inv_rms_x) * nw, 0, dt + i);
    }
}

__kernel void silu_mul_to_f32(
    __global const float *gate, int ld_gate,
    __global const float *up,   int ld_up,
    __global float *dst,        int ld_dst,
    int n_tok, int FF, int act_type)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    const int lid = (int)get_local_id(0);
    __global const float *gt = gate + (size_t)tok * ld_gate;
    __global const float *ut = up   + (size_t)tok * ld_up;
    __global float *dt       = dst  + (size_t)tok * ld_dst;
    for (int i = lid * 8; i < FF; i += 512) {
        vstore8(act_mul8(vload8(0, gt + i), vload8(0, ut + i), act_type), 0, dt + i);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_prep_alpha_beta_f32(
    __global const float * restrict fa, int ld_fa,
    __global const float * restrict alpha_w,
    __global const float * restrict beta_w,
    __global const float * restrict ssm_dt,
    __global const float * restrict ssm_a,
    __global float * restrict decay_out,
    __global float * restrict beta_out,
    int n_tok, int E, int H_v)
{
    __local float sa[8], sb[8];
    const int hv = (int)get_group_id(0);
    const int t  = (int)get_group_id(1);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid = sg * 8 + lane;
    if (hv >= H_v || t >= n_tok) return;

    __global const float *xt = fa + (size_t)t * ld_fa;
    __global const float *aw = alpha_w + (size_t)hv * E;
    __global const float *bw = beta_w  + (size_t)hv * E;
    float acc_a = 0.0f, acc_b = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 xv = vload8(0, xt + i);
        float8 a8 = vload8(0, aw + i) * xv;
        float8 b8 = vload8(0, bw + i) * xv;
        acc_a += a8.s0 + a8.s1 + a8.s2 + a8.s3 + a8.s4 + a8.s5 + a8.s6 + a8.s7;
        acc_b += b8.s0 + b8.s1 + b8.s2 + b8.s3 + b8.s4 + b8.s5 + b8.s6 + b8.s7;
    }
    float sg_a = sub_group_reduce_add(acc_a);
    float sg_b = sub_group_reduce_add(acc_b);
    if (lane == 0) { sa[sg] = sg_a; sb[sg] = sg_b; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float ta = sub_group_reduce_add(sa[lane]);
        float tb = sub_group_reduce_add(sb[lane]);
        if (lane == 0) {
            float ab = ta + ssm_dt[hv];
            float sp = ab > 20.0f ? ab : log1p(exp(ab));
            decay_out[(size_t)t * H_v + hv] = exp(sp * ssm_a[hv]);
            beta_out [(size_t)t * H_v + hv] = 1.0f / (1.0f + exp(-tb));
        }
    }
}


__kernel void inkling_copy_f32(__global float * restrict dst, __global const float * restrict src, uint count) {
    uint i = (uint)get_global_id(0);
    if (i < count) dst[i] = src[i];
}

__kernel void inkling_add_f32(__global float * restrict dst, __global const float * restrict a, __global const float * restrict b, uint count) {
    uint i = (uint)get_global_id(0);
    if (i < count) dst[i] = a[i] + b[i];
}

/* Mix n_blocks + 1 states using n_q queries. local_size = 256, groupCountX = n_tok. */
__kernel void inkling_mix_f32(
    __global const float * restrict blocks_base, int n_blocks,
    __global const float * restrict cur,
    __global const float * restrict query, int n_q,
    __global float * restrict out,
    int n_tok, int E)
{
    __local float inv_rms[64];
    __local float w_sm[4][64];

    const int t = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (t >= n_tok) return;

    const int S = n_blocks + 1;
    const float qscale = rsqrt((float)E);

    for (int s = 0; s < S; s++) {
        __global const float *src = (s < n_blocks)
            ? (blocks_base + ((size_t)s * n_tok + t) * E)
            : (cur + (size_t)t * E);
        float ss = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int i = lid; i < E; i += 256) {
            float v = src[i];
            ss = fma(v, v, ss);
            if (n_q > 0) d0 = fma(v, query[i], d0);
            if (n_q > 1) d1 = fma(v, query[E + i], d1);
            if (n_q > 2) d2 = fma(v, query[2 * E + i], d2);
            if (n_q > 3) d3 = fma(v, query[3 * E + i], d3);
        }
        float tot_ss = work_group_reduce_add(ss);
        float ir = rsqrt(tot_ss / (float)E + 1e-6f);
        if (lid == 0) inv_rms[s] = ir;
        if (n_q > 0) { float t0 = work_group_reduce_add(d0); if (lid == 0) w_sm[0][s] = t0 * ir * qscale; }
        if (n_q > 1) { float t1 = work_group_reduce_add(d1); if (lid == 0) w_sm[1][s] = t1 * ir * qscale; }
        if (n_q > 2) { float t2 = work_group_reduce_add(d2); if (lid == 0) w_sm[2][s] = t2 * ir * qscale; }
        if (n_q > 3) { float t3 = work_group_reduce_add(d3); if (lid == 0) w_sm[3][s] = t3 * ir * qscale; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < n_q) {
        float mx = -INFINITY;
        for (int s = 0; s < S; s++) mx = fmax(mx, w_sm[lid][s]);
        float sum = 0.0f;
        for (int s = 0; s < S; s++) {
            float e = exp(w_sm[lid][s] - mx);
            w_sm[lid][s] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;
        for (int s = 0; s < S; s++) w_sm[lid][s] *= inv_sum * inv_rms[s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = lid; i < E; i += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int s = 0; s < S; s++) {
            __global const float *src = (s < n_blocks)
                ? (blocks_base + ((size_t)s * n_tok + t) * E)
                : (cur + (size_t)t * E);
            float v = src[i];
            if (n_q > 0) a0 = fma(w_sm[0][s], v, a0);
            if (n_q > 1) a1 = fma(w_sm[1][s], v, a1);
            if (n_q > 2) a2 = fma(w_sm[2][s], v, a2);
            if (n_q > 3) a3 = fma(w_sm[3][s], v, a3);
        }
        if (n_q > 0) out[((size_t)0 * n_tok + t) * E + i] = a0;
        if (n_q > 1) out[((size_t)1 * n_tok + t) * E + i] = a1;
        if (n_q > 2) out[((size_t)2 * n_tok + t) * E + i] = a2;
        if (n_q > 3) out[((size_t)3 * n_tok + t) * E + i] = a3;
    }
}

/* Normalize cur and msg into gf_tmp[t][0..2E-1]. local_size = 256, groupCountX = n_tok. */
__kernel void inkling_ctrl_norm_f32(
    __global const float * restrict cur,
    __global const float * restrict msg,
    __global float * restrict gf_tmp,
    int n_tok, int E)
{
    const int t = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (t >= n_tok) return;
    __global const float *cp = cur + (size_t)t * E;
    __global const float *mp = msg + (size_t)t * E;
    __global float *gp = gf_tmp + (size_t)t * 2 * E;

    float ssc = 0.0f, ssm = 0.0f;
    for (int i = lid; i < E; i += 256) {
        float vc = cp[i], vm = mp[i];
        ssc = fma(vc, vc, ssc);
        ssm = fma(vm, vm, ssm);
    }
    float irc = rsqrt(work_group_reduce_add(ssc) / (float)E + 1e-6f);
    float irm = rsqrt(work_group_reduce_add(ssm) / (float)E + 1e-6f);
    for (int i = lid; i < E; i += 256) {
        gp[i]     = cp[i] * irc;
        gp[E + i] = mp[i] * irm;
    }
}

/* gate_tmp[t][r] = dot(gf_tmp[t], w_down[r], 2*E). local_size = 256, groupCountX = rank, groupCountY = n_tok. */
__kernel void inkling_ctrl_down_f32(
    __global const float * restrict gf_tmp,
    __global const float * restrict w_down,
    __global float * restrict gate_tmp,
    int n_tok, int E, int rank)
{
    const int r = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (r >= rank || t >= n_tok) return;
    __global const float *gp = gf_tmp + (size_t)t * 2 * E;
    __global const float *wp = w_down + (size_t)r * 2 * E;
    float acc = 0.0f;
    for (int i = lid; i < 2 * E; i += 256)
        acc = fma(gp[i], wp[i], acc);
    float sum = work_group_reduce_add(acc);
    if (lid == 0) gate_tmp[(size_t)t * rank + r] = sum;
}

/* out[t,i] = cur[t,i] - tanh(g*w_fgt)*cur[t,i] + tanh(g*w_gain)*msg[t,i]. local_size = 64, groupCountX = (E+63)/64, groupCountY = n_tok. */
__kernel void inkling_ctrl_apply_f32(
    __global const float * restrict cur,
    __global const float * restrict msg,
    __global const float * restrict gate_tmp,
    __global const float * restrict w_gain,
    __global const float * restrict w_fgt,
    __global float * restrict out,
    int n_tok, int E, int rank)
{
    __local float g_slm[128];
    const int i = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (t >= n_tok) return;
    if (lid < rank) g_slm[lid] = gate_tmp[(size_t)t * rank + lid];
    if (rank > 64 && lid + 64 < rank) g_slm[lid + 64] = gate_tmp[(size_t)t * rank + lid + 64];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (i >= E) return;
    __global const float *wg = w_gain + (size_t)i * rank;
    __global const float *wf = w_fgt  + (size_t)i * rank;
    float dg = 0.0f, df = 0.0f;
    for (int r = 0; r < rank; r++) {
        float gv = g_slm[r];
        dg = fma(gv, wg[r], dg);
        df = fma(gv, wf[r], df);
    }
    float gain = tanh(dg);
    float fgt  = tanh(df);
    size_t idx = (size_t)t * E + i;
    float cv = cur[idx], mv = msg[idx];
    out[idx] = cv - fgt * cv + gain * mv;
}

/* Causal shortconv (conv_k <= 16) + optional dynamic taps + state update. local_size = 64, groupCountX = (C+63)/64. */
__kernel void inkling_conv1d_f32(
    __global float * restrict cur, int C,
    __global const float * restrict weight,
    __global const float * restrict dynamic,
    int n_heads,
    __global float * restrict state, int sconv_stride, int ch_off,
    int n_tok, int K,
    __global float * restrict snaps, ulong snap_stride, ulong snap_layer_off)
{
    const int ch = (int)get_global_id(0);
    if (ch >= C) return;

    const int hd = n_heads > 0 ? C / n_heads : C;
    const float scale = rsqrt((float)((dynamic ? 2 : 1) * K + 1));
    __global float *st_ch = state + ch_off;
    __global const float *w = weight + (size_t)ch * K;
    const int h = dynamic ? (ch / hd) : 0;

    float hist[16];
    for (int k = 0; k < K - 1; k++)
        hist[k] = st_ch[(size_t)k * sconv_stride + ch];

    for (int t = 0; t < n_tok; t++) {
        float x_cur = cur[(size_t)t * C + ch];
        float acc = x_cur;
        for (int k = 0; k < K - 1; k++) acc = fma(w[k], hist[k], acc);
        acc = fma(w[K - 1], x_cur, acc);
        if (dynamic) {
            __global const float *tap = dynamic + ((size_t)t * n_heads + h) * K;
            acc = fma(tap[0], x_cur, acc);
            for (int lag = 1; lag < K; lag++)
                acc = fma(tap[lag], hist[K - 1 - lag], acc);
        }
        cur[(size_t)t * C + ch] = acc * scale;
        for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
        hist[K - 2] = x_cur;
        if (snaps) {
            __global float *st_t = snaps + (ulong)t * snap_stride + snap_layer_off;
            for (int k = 0; k < K - 1; k++)
                st_t[(size_t)k * sconv_stride + ch] = hist[k];
        }
    }
    for (int k = 0; k < K - 1; k++)
        st_ch[(size_t)k * sconv_stride + ch] = hist[k];
}

/* Scale + L2 clip + optional tau. local_size = 32, groupCountX = n_heads, groupCountY = n_tok. */
__kernel void inkling_l2_clip_tau_f32(
    __global float * restrict cur, int dim, int n_heads,
    __global const float * restrict scale,
    float threshold, int apply_tau, int pos0, float alpha, float inv_floor, int n_tok)
{
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (h >= n_heads || t >= n_tok) return;

    float tau = 1.0f;
    if (apply_tau) {
        float ratio = fmax(1.0f, (float)(pos0 + t + 1) * inv_floor);
        tau = 1.0f + alpha * log(ratio);
    }

    __global float *v = cur + ((size_t)t * n_heads + h) * dim;
    __global const float *sc = scale ? (scale + (size_t)h * dim) : 0;
    float ss = 0.0f;
    for (int i = lid; i < dim; i += 32) {
        float val = sc ? (v[i] * sc[i]) : v[i];
        if (sc) v[i] = val;
        ss = fma(val, val, ss);
    }
    float norm = sqrt(work_group_reduce_add(ss)) + 1e-6f;
    float factor = clamp(threshold / norm, 0.0f, 1.0f) * tau;
    for (int i = lid; i < dim; i += 32)
        v[i] *= factor;
}

/* V RMSNorm + store K, V into FP16 KV cache. local_size = 32, groupCountX = KV, groupCountY = n_tok. */
__kernel void inkling_kv_store_f16(
    __global const float * restrict k,
    __global float * restrict v,
    __global half * restrict kc,
    __global half * restrict vc,
    int pos0, int win, int cap_a, float eps, int n_tok, int KV, int D)
{
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (h >= KV || t >= n_tok) return;

    const int kvd = KV * D;
    __global const float *kh = k + (size_t)t * kvd + (size_t)h * D;
    __global float       *vh = v + (size_t)t * kvd + (size_t)h * D;
    float ss = 0.0f;
    for (int d = lid; d < D; d += 32) {
        float val = vh[d];
        ss = fma(val, val, ss);
    }
    float ir = rsqrt(work_group_reduce_add(ss) / (float)D + eps);
    int pos = pos0 + t;
    int slot = win ? (pos % cap_a) : pos;
    __global half *kd = kc + (size_t)slot * kvd + (size_t)h * D;
    __global half *vd = vc + (size_t)slot * kvd + (size_t)h * D;
    for (int d = lid; d < D; d += 32) {
        float vn = vh[d] * ir;
        vh[d] = vn;
        kd[d] = (half)kh[d];
        vd[d] = (half)vn;
    }
}

/* Relative-position bias table: table_tmp[t, h, d] = dot(rel_bias[d], r[t, h], n_rel) - sinks[t, h].
 * local_size = 64, groupCountX = H, groupCountY = n_tok. */
__kernel void inkling_rel_table_f32(
    __global const float * restrict r,
    __global const float * restrict rel_bias,
    __global const float * restrict sinks,
    __global float * restrict table_tmp,
    int pos0, int n_tok, int H, int n_rel, int n_ext)
{
    __local float r_slm[32];
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (h >= H || t >= n_tok) return;

    const int idx = t * H + h;
    if (lid < n_rel) r_slm[lid] = r[(size_t)idx * n_rel + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int qpos = pos0 + t;
    const int dmax = qpos + 1 < n_ext ? qpos + 1 : n_ext;
    const float sink = sinks[idx];
    __global float *tbl = table_tmp + (size_t)idx * n_ext;

    for (int d = lid; d < dmax; d += 64) {
        __global const float *rb = rel_bias + (size_t)d * n_rel;
        float acc = 0.0f;
        for (int k = 0; k < n_rel; k++) acc = fma(rb[k], r_slm[k], acc);
        tbl[d] = acc - sink;
    }
}

/* Inkling-2 XMX FlashAttention with relative-position bias table + virtual sink (m=0, l=1, acc=0).
 * D=128, FP16 KV cache, local_size = 64 (8 subgroups), 16 tokens per WG. */

__kernel void inkling_situ_f16(
    __global const float * restrict gu,
    __global half * restrict dst_f16,
    __global const float * restrict pair_scales,
    int n_pairs, int FF, float beta, float linear_beta)
{
    const int i = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int p = (int)get_group_id(1);
    if (i >= FF || p >= n_pairs) return;
    float sc = pair_scales ? pair_scales[p] : 1.0f;
    float g = gu[(size_t)p * 2 * FF + i] * sc;
    float u = gu[(size_t)p * 2 * FF + FF + i] * sc;
    float act = beta * tanh(g / beta) * (1.0f / (1.0f + exp(-g)));
    if (linear_beta > 0.0f) u = linear_beta * tanh(u / linear_beta);
    dst_f16[(size_t)p * FF + i] = (half)(act * u);
}

/* Scatter-add weighted expert outputs into moe_out[t][E]. local_size = 64, groupCountX = (E+63)/64, groupCountY = n_tok. */
__kernel void inkling_moe_scatter_add_f32(
    __global float * restrict moe_out,
    __global const float * restrict dn_out,
    __global const int * restrict tok_batch_slot,
    __global const float * restrict weights,
    int n_tok, int K, int E, int zero_init)
{
    const int i = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int t = (int)get_group_id(1);
    if (i >= E || t >= n_tok) return;
    float acc = zero_init ? 0.0f : moe_out[(size_t)t * E + i];
    for (int k = 0; k < K; k++) {
        int slot = tok_batch_slot[t * K + k];
        if (slot >= 0) {
            float w = weights[t * K + k];
            acc = fma(w, dn_out[(size_t)slot * E + i], acc);
        }
    }
    moe_out[(size_t)t * E + i] = acc;
}

/* GPU MoE top-K router: F32 dot product -> sigmoid -> + exp_b -> top-K -> normalize * w_scale * dn_scale.
 * local_size = 128 (16 subgroups of 8), groupCountX = n_tok, groupCountY = 1. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void inkling_moe_route_top8(
    __global const float * restrict x_norm,
    __global const float * restrict gate_w,
    __global const float * restrict exp_b,
    __global const float * restrict dn_scale,
    __global int * restrict moe_ids,
    __global float * restrict scaled_weights,
    int E, int n_exp, int K, float w_scale)
{
    __local float slm_probs[256];
    __local uchar slm_used[256];

    const int t = (int)get_group_id(0);
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    slm_used[lid] = 0;
    if (lid + 128 < 256) slm_used[lid + 128] = 0;

    __global const float *xn = x_norm + (size_t)t * E;
    if ((E & 3) == 0) {
        const int E4 = E >> 2;
        __global const float4 *xn4 = (__global const float4 *)xn;
        for (int e_id = sg_id; e_id < n_exp; e_id += 16) {
            __global const float4 *gw4 = (__global const float4 *)(gate_w + (size_t)e_id * E);
            float sum = 0.0f;
            for (int i = lane; i < E4; i += 8) {
                float4 xv = xn4[i], gv = gw4[i];
                sum = fma(xv.x, gv.x, fma(xv.y, gv.y, fma(xv.z, gv.z, fma(xv.w, gv.w, sum))));
            }
            float lg = sub_group_reduce_add(sum);
            if (lane == 0) slm_probs[e_id] = 1.0f / (1.0f + exp(-lg));
        }
    } else {
        for (int e_id = sg_id; e_id < n_exp; e_id += 16) {
            __global const float *gw = gate_w + (size_t)e_id * E;
            float sum = 0.0f;
            for (int i = lane; i < E; i += 8) sum = fma(xn[i], gw[i], sum);
            float lg = sub_group_reduce_add(sum);
            if (lane == 0) slm_probs[e_id] = 1.0f / (1.0f + exp(-lg));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < K; k++) {
            float best_sc = -INFINITY;
            int best_id = 0x7fffffff;
            for (int e_id = lane; e_id < n_exp; e_id += 8) {
                if (!slm_used[e_id]) {
                    float sc = slm_probs[e_id] + (exp_b ? exp_b[e_id] : 0.0f);
                    if (sc > best_sc) { best_sc = sc; best_id = e_id; }
                }
            }
            float gmax = sub_group_reduce_max(best_sc);
            int cand = (best_sc == gmax) ? best_id : 0x7fffffff;
            int winner = sub_group_reduce_min(cand);
            if (lane == 0) {
                slm_used[winner] = 1;
                float p = slm_probs[winner];
                w_sum += p;
                moe_ids[t * K + k] = winner;
                scaled_weights[t * K + k] = p * (dn_scale ? dn_scale[winner] : 1.0f);
            }
        }
        if (lane == 0) {
            float inv = w_scale / (w_sum + 1e-20f);
            for (int k = 0; k < K; k++) scaled_weights[t * K + k] *= inv;
        }
    }
}

/* Build expert bucket offsets, tok_batch_slot, pair_src_tok, pair_scales, and grouped GEMM tile descriptors.
 * local_size = 256, groupCountX = 1, groupCountY = 1. */
__kernel void inkling_moe_bucket_plan(
    __global const int * restrict moe_ids,
    __global const float * restrict gu_scale,
    __global int * restrict tok_batch_slot,
    __global int * restrict pair_src_tok,
    __global float * restrict pair_scales,
    __global int4 * restrict tiles,
    __global int * restrict n_tiles_out,
    int n_pairs, int K, int n_exp, int tile_m)
{
    __local volatile int slm_cnt[256];
    __local int slm_off[256];
    __local volatile int slm_cur[256];
    __local int slm_tcnt[256];
    __local int slm_toff[256];

    const int lid = (int)get_local_id(0);
    slm_cnt[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int pk = lid; pk < n_pairs; pk += 256)
        atomic_inc(&slm_cnt[moe_ids[pk]]);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        int off = 0, toff = 0;
        for (int e = 0; e < n_exp; e++) {
            int c = slm_cnt[e];
            int tc = (c + tile_m - 1) / tile_m;
            slm_off[e] = off;
            slm_cur[e] = off;
            slm_tcnt[e] = tc;
            slm_toff[e] = toff;
            off += c;
            toff += tc;
        }
        n_tiles_out[0] = toff;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int pk = lid; pk < n_pairs; pk += 256) {
        int e = moe_ids[pk];
        int pos = atomic_inc(&slm_cur[e]);
        tok_batch_slot[pk] = pos;
        pair_src_tok[pos] = pk / K;
        pair_scales[pos] = gu_scale ? gu_scale[e] : 1.0f;
    }

    if (lid < n_exp) {
        int c = slm_cnt[lid];
        if (c > 0) {
            int tc = slm_tcnt[lid];
            int toff = slm_toff[lid];
            int eoff = slm_off[lid];
            for (int mt = 0; mt < tc; mt++)
                tiles[toff + mt] = (int4)(lid, eoff, c, mt * tile_m);
        }
    }
}

/* Scatter x_norm[t, E] -> moe_in_f16[pos, E] using pair_src_tok[pos].
 * local_size = 64, groupCountX = (E+63)/64, groupCountY = n_pairs. */
__kernel void inkling_moe_scatter_in_f16(
    __global const float * restrict x_norm,
    __global const int * restrict pair_src_tok,
    __global half * restrict moe_in_f16,
    int E, int n_pairs)
{
    const int i = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int p = (int)get_group_id(1);
    if (i >= E || p >= n_pairs) return;
    const int t = pair_src_tok[p];
    moe_in_f16[(size_t)p * E + i] = (half)x_norm[(size_t)t * E + i];
}

__kernel void inkling_moe_scatter_in_f16_h(
    __global const half * restrict x_f16,
    __global const int * restrict pair_src_tok,
    __global half * restrict moe_in_f16,
    int E, int n_pairs)
{
    const int i = ((int)get_group_id(0) * 64 + (int)get_local_id(0)) * 4;
    const int p = (int)get_group_id(1);
    if (i >= E || p >= n_pairs) return;
    const int t = pair_src_tok[p];
    if (i + 4 <= E) {
        vstore4(vload4(0, x_f16 + (size_t)t * E + i), 0, moe_in_f16 + (size_t)p * E + i);
    } else {
        for (int k = i; k < E; k++) moe_in_f16[(size_t)p * E + k] = x_f16[(size_t)t * E + k];
    }
}

/* Indirect grouped NVFP4 x FP16 XMX kernel (tile_m = 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */

__kernel void hadamard_f16(
    __global const half * restrict src,
    __global half * restrict dst,
    __global const char * restrict sign,
    int ld_src, int ld_dst,
    int block_size, int nk, int rep, int hd)
{
    __local float smem[4096];
    __local float smax[16];
    const int base = (int)get_group_id(0) * block_size;
    const int t    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    __global const half *sp = src + (size_t)t * ld_src;
    for (int i = lid; i < block_size; i += 256) {
        int col = base + i;
        int src_col = col;
        if (rep > 1) {
            int d = col % hd, kr = col / hd;
            int r = kr % rep, k = kr / rep;
            src_col = (r * nk + k) * hd + d;
        }
        float v = (float)sp[src_col];
        if (sign) v *= (float)sign[col];
        smem[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int span = 1; span < block_size; span <<= 1) {
        for (int pair = lid; pair < (block_size >> 1); pair += 256) {
            int k = (pair & ~(span - 1)) << 1;
            int j = pair & (span - 1);
            int idx0 = k + j, idx1 = idx0 + span;
            float a = smem[idx0], b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sc = rsqrt((float)block_size);
    __global half *dp = dst + (size_t)t * ld_dst + base;
    for (int i = lid; i < block_size; i += 256)
        dp[i] = (half)(smem[i] * sc);
}

__kernel void hadamard_f32(
    __global const float * restrict src,
    __global float * restrict dst,
    __global const char * restrict sign,
    int ld_src, int ld_dst,
    int block_size, int nk, int rep, int hd)
{
    __local float smem[4096];
    __local float smax[16];
    const int base = (int)get_group_id(0) * block_size;
    const int t    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    __global const float *sp = src + (size_t)t * ld_src;
    for (int i = lid; i < block_size; i += 256) {
        int col = base + i;
        int src_col = col;
        if (rep > 1) {
            int d = col % hd, kr = col / hd;
            int r = kr % rep, k = kr / rep;
            src_col = (r * nk + k) * hd + d;
        }
        float v = sp[src_col];
        if (sign) v *= (float)sign[col];
        smem[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int span = 1; span < block_size; span <<= 1) {
        for (int pair = lid; pair < (block_size >> 1); pair += 256) {
            int k = (pair & ~(span - 1)) << 1;
            int j = pair & (span - 1);
            int idx0 = k + j, idx1 = idx0 + span;
            float a = smem[idx0], b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sc = rsqrt((float)block_size);
    __global float *dp = dst + (size_t)t * ld_dst + base;
    for (int i = lid; i < block_size; i += 256)
        dp[i] = smem[i] * sc;
}


/* Zero-SLM subgroup-16 Walsh-Hadamard 128 + Q8_128 quantization from FP16 activations.
 * local_size = 128 (8 subgroups of 16), 8 blocks of 128 cols per WG. */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hadamard128_f16_q8_128(
    __global const half * restrict src,
    __global uchar * restrict dst_qa,
    __global const char * restrict sign,
    int ld_src, int qstride_bytes,
    int n_blk_total, int nk, int rep, int hd)
{
    const int blk_idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    const int t       = (int)get_group_id(1);
    if (blk_idx >= n_blk_total) return;
    const int lane    = get_sub_group_local_id();
    const int col     = blk_idx * 128 + lane * 8;
    __global const half *sp = src + (size_t)t * ld_src;
    float8 v;
    if (rep > 1) {
        int d = col % hd, kr = col / hd;
        int r = kr % rep, k = kr / rep;
        int src_col = (r * nk + k) * hd + d;
        v = convert_float8(vload8(0, sp + src_col));
    } else {
        v = convert_float8(vload8(0, sp + col));
    }
    if (sign) v *= convert_float8(vload8(0, sign + col));
    had128_sg16_q8_128(v, lane, dst_qa + (size_t)t * qstride_bytes + (size_t)blk_idx * 132);
}

/* Fused RMSNorm -> optional FP16 + Hadamard128 + Q8_128. local_size = 128 (8 subgroups of 16). */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rmsnorm_f16_had128_q8(
    __global const float * restrict x, int ldx,
    __global const float * restrict w,
    __global half * restrict ha, int ld_ha,
    __global uchar * restrict dst_qa, int qstride_bytes,
    __global const char * restrict sign,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 16 + lane;
    __global const float *xt = x + (size_t)tok * ldx;
    float sum = 0.0f;
    for (int i = lid * 8; i < E; i += 1024) {
        float8 v = vload8(0, xt + i);
        sum = fma(v.s0, v.s0, sum); sum = fma(v.s1, v.s1, sum);
        sum = fma(v.s2, v.s2, sum); sum = fma(v.s3, v.s3, sum);
        sum = fma(v.s4, v.s4, sum); sum = fma(v.s5, v.s5, sum);
        sum = fma(v.s6, v.s6, sum); sum = fma(v.s7, v.s7, sum);
    }
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_sum[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float s = (lane < 8) ? slm_sum[lane] : 0.0f;
        float total = sub_group_reduce_add(s);
        if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = slm_sum[0];
    const int n_blk = E >> 7;
    __global half *ht = ha ? (ha + (size_t)tok * ld_ha) : 0;
    __global uchar *qt = dst_qa + (size_t)tok * qstride_bytes;
    for (int blk = sg_id; blk < n_blk; blk += 8) {
        const int col = blk * 128 + lane * 8;
        float8 norm = vload8(0, xt + col) * inv_rms * vload8(0, w + col);
        if (ht) vstore8(convert_half8(norm), 0, ht + col);
        if (sign) norm *= convert_float8(vload8(0, sign + col));
        had128_sg16_q8_128(norm, lane, qt + (size_t)blk * 132);
    }
}

/* Fused Add + RMSNorm (+ optional out_scale) -> optional FP16 + Hadamard128 + Q8_128.
 * local_size = 128 (8 subgroups of 16). */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void fused_add_rmsnorm_f16_had128_q8(
    __global float * restrict x, int ldx,
    __global const float * restrict res, int ld_res,
    __global const float * restrict post_w,
    __global const float * restrict next_w,
    __global half * restrict ha, int ld_ha,
    __global uchar * restrict dst_qa, int qstride_bytes,
    __global const char * restrict sign,
    int n_tok, int E, float eps, float out_scale)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 16 + lane;
    __global float *xt       = x   + (size_t)tok * ldx;
    __global const float *rt = res + (size_t)tok * ld_res;

    float inv_rms_res = 1.0f;
    if (post_w) {
        float sum_res = 0.0f;
        for (int i = lid * 8; i < E; i += 1024) {
            float8 r = vload8(0, rt + i);
            sum_res = fma(r.s0, r.s0, sum_res); sum_res = fma(r.s1, r.s1, sum_res);
            sum_res = fma(r.s2, r.s2, sum_res); sum_res = fma(r.s3, r.s3, sum_res);
            sum_res = fma(r.s4, r.s4, sum_res); sum_res = fma(r.s5, r.s5, sum_res);
            sum_res = fma(r.s6, r.s6, sum_res); sum_res = fma(r.s7, r.s7, sum_res);
        }
        float sg_res = sub_group_reduce_add(sum_res);
        if (lane == 0) slm_sum[sg_id] = sg_res;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_id == 0) {
            float s = (lane < 8) ? slm_sum[lane] : 0.0f;
            float total = sub_group_reduce_add(s);
            if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        inv_rms_res = slm_sum[0];
    }

    float sum_x = 0.0f;
    for (int i = lid * 8; i < E; i += 1024) {
        float8 v = vload8(0, xt + i);
        float8 r = vload8(0, rt + i);
        float8 new_v = post_w ? ((v + (r * inv_rms_res) * vload8(0, post_w + i)) * out_scale)
                              : ((v + r) * out_scale);
        vstore8(new_v, 0, xt + i);
        sum_x = fma(new_v.s0, new_v.s0, sum_x); sum_x = fma(new_v.s1, new_v.s1, sum_x);
        sum_x = fma(new_v.s2, new_v.s2, sum_x); sum_x = fma(new_v.s3, new_v.s3, sum_x);
        sum_x = fma(new_v.s4, new_v.s4, sum_x); sum_x = fma(new_v.s5, new_v.s5, sum_x);
        sum_x = fma(new_v.s6, new_v.s6, sum_x); sum_x = fma(new_v.s7, new_v.s7, sum_x);
    }
    float sg_x = sub_group_reduce_add(sum_x);
    if (lane == 0) slm_sum[sg_id] = sg_x;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float s = (lane < 8) ? slm_sum[lane] : 0.0f;
        float total = sub_group_reduce_add(s);
        if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_rms_x = slm_sum[0];
    const int n_blk = E >> 7;
    __global half *ht = ha ? (ha + (size_t)tok * ld_ha) : 0;
    __global uchar *qt = dst_qa + (size_t)tok * qstride_bytes;
    for (int blk = sg_id; blk < n_blk; blk += 8) {
        const int col = blk * 128 + lane * 8;
        float8 norm = vload8(0, xt + col) * inv_rms_x * vload8(0, next_w + col);
        if (ht) vstore8(convert_half8(norm), 0, ht + col);
        if (sign) norm *= convert_float8(vload8(0, sign + col));
        had128_sg16_q8_128(norm, lane, qt + (size_t)blk * 132);
    }
}

/* Fused GDN per-head RMSNorm * SiLU(gate) + grouped head permutation + Hadamard128 + Q8_128.
 * S must be 128. local_size = 128 (8 subgroups of 16, 1 head per subgroup). */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gdn_norm_gate_had128_q8(
    __global const float * restrict o, int ld_o,
    __global const float * restrict z, int ld_z,
    __global const float * restrict nw,
    __global uchar * restrict dst_qa, int qstride_bytes,
    __global const char * restrict sign,
    int n_tok, int H_v, int nk, int rep, float eps)
{
    const int idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    if (idx >= n_tok * H_v) return;
    const int lane   = get_sub_group_local_id();
    const int t      = idx / H_v;
    const int hv_out = idx - t * H_v;
    int hv_in = hv_out;
    if (rep > 1) {
        int r = hv_out % rep, k = hv_out / rep;
        hv_in = r * nk + k;
    }
    const int off_lane = lane * 8;
    float8 ov = vload8(0, o + (size_t)t * ld_o + (size_t)hv_in * 128 + off_lane);
    float8 zv = vload8(0, z + (size_t)t * ld_z + (size_t)hv_in * 128 + off_lane);
    float sum = dot(ov.s0123, ov.s0123) + dot(ov.s4567, ov.s4567);
    float inv = rsqrt(sub_group_reduce_add(sum) / 128.0f + eps);
    float8 res = (ov * inv) * vload8(0, nw + off_lane) * (zv * native_recip(1.0f + native_exp(-zv)));
    if (sign) res *= convert_float8(vload8(0, sign + hv_out * 128 + off_lane));
    had128_sg16_q8_128(res, lane, dst_qa + (size_t)t * qstride_bytes + (size_t)hv_out * 132);
}

/* Fused Gate + Up PTQ1_0 x Q8_128 INT8 XMX GEMM + SiLU/GELU*Up + Hadamard128 + Q8_128 epilogue.
 * local_size = 128 (16 subgroups of 8), 128 cols (= 1 had128 block) x 64 tokens per WG. */

/* General Walsh-Hadamard block transform on FP16 activations -> block_q8_128 output.
 * local_size = 128 (16 subgroups of 8), groupCountX = width / block_size, groupCountY = n_tok. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hadamard_f16_q8(
    __global const half * restrict src,
    __global uchar * restrict dst_qa,
    __global const char * restrict sign,
    int ld_src, int qstride_bytes,
    int block_size, int nk, int rep, int hd)
{
    __local float smem[4096];
    __local float smax[16];
    const int base  = (int)get_group_id(0) * block_size;
    const int t     = (int)get_group_id(1);
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    __global const half *sp = src + (size_t)t * ld_src;
    for (int i = lid; i < block_size; i += 128) {
        int col = base + i;
        int src_col = col;
        if (rep > 1) {
            int d = col % hd, kr = col / hd;
            int r = kr % rep, k = kr / rep;
            src_col = (r * nk + k) * hd + d;
        }
        float v = (float)sp[src_col];
        if (sign) v *= (float)sign[col];
        smem[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int span = 1; span < block_size; span <<= 1) {
        for (int pair = lid; pair < (block_size >> 1); pair += 128) {
            int k = (pair & ~(span - 1)) << 1;
            int j = pair & (span - 1);
            int idx0 = k + j, idx1 = idx0 + span;
            float a = smem[idx0], b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sc = rsqrt((float)block_size);
    const int nb_blk = block_size >> 7;
    __global uchar *dp = dst_qa + (size_t)t * qstride_bytes + (size_t)(base >> 7) * 132;
    for (int b = 0; b < nb_blk; b++) {
        float lmax = 0.0f;
        for (int i = lid; i < 128; i += 128) {
            float v = smem[b * 128 + i] * sc;
            smem[b * 128 + i] = v;
            lmax = fabs(v);
        }
        float sg_max = sub_group_reduce_max(lmax);
        if (lane == 0) smax[sg_id] = sg_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        float bmax = 0.0f;
        for (int s = 0; s < 16; s++) bmax = fmax(bmax, smax[s]);
        float d = bmax / 127.0f;
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        __global uchar *bp = dp + (size_t)b * 132;
        if (lid == 0) *(__global float *)bp = d;
        bp[4 + lid] = as_uchar(convert_char_rte(smem[b * 128 + lid] * id));
    }
}

/* Lossless BF16 x FP16 GEMM/GEMV: local_size = 128 (8 subgroups of 16), 8 rows x 1 token per WG. */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_bf16_f16(
    __global const ushort * restrict w_bf16,
    __global const half * restrict A,
    __global float * restrict Y,
    int out_rows, int K, int ld_a, int ldy, int n_tok)
{
    const int r    = (int)get_group_id(0) * 8 + get_sub_group_id();
    const int t    = (int)get_group_id(1);
    const int lane = get_sub_group_local_id();
    if (r >= out_rows || t >= n_tok) return;

    __global const ushort *wr = w_bf16 + (size_t)r * K;
    __global const half *at   = A + (size_t)t * ld_a;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 16) {
        float w = as_float((uint)wr[k] << 16);
        float a = convert_float(at[k]);
        acc = fma(w, a, acc);
    }
    float sum = sub_group_reduce_add(acc);
    if (lane == 0) Y[(size_t)t * ldy + r] = sum;
}

/* Qwen4exp Hyper-Connections & Shared Expert async kernels (zero host syncs). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void q4_hc_norm_f16(
    __global const float * restrict res_hc,
    __global const float * restrict w_norm,
    __global float * restrict xn,
    __global half * restrict ha,
    int n_tok, int E, int hc, float eps)
{
    const int gid = (int)get_group_id(0);
    const int t = gid / hc;
    const int s = gid - t * hc;
    if (t >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const size_t base = (size_t)gid * E;
    __global const float *rp = res_hc + base;
    __global const float *wp = w_norm + (size_t)s * E;
    __global float *xp = xn + base;
    __global half  *hp = ha + base;

    float sum = 0.0f;
    for (int i = lid; i < E; i += 64) {
        float v = rp[i];
        sum = fma(v, v, sum);
    }
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_sum[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = rsqrt(tot / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_rms = slm_sum[0];
    for (int i = lid; i < E; i += 64) {
        float val = rp[i] * inv_rms * wp[i];
        xp[i] = val;
        hp[i] = convert_half(val);
    }
}

__kernel void q4_hc_silu_split_f16(
    __global const float * restrict lo_ij, int ld_lo,
    __global half * restrict ha,
    __global float * restrict inject_out,
    int n_tok, int lr, int hc, float inv_hc)
{
    const int t   = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (t >= n_tok) return;

    __global const float *row = lo_ij + (size_t)t * ld_lo;
    __global half *hp = ha + (size_t)t * lr;
    for (int i = lid; i < lr; i += 64) {
        float x = row[i] * inv_hc;
        hp[i] = convert_half(x / (1.0f + exp(-x)));
    }
    if (inject_out && lid < hc) {
        if (ld_lo >= lr + hc)
            inject_out[(size_t)t * hc + lid] = row[lr + lid] * inv_hc;
        else
            inject_out[(size_t)t * hc + lid] *= inv_hc;
    }
}

__kernel void q4_hc_mix_out(
    __global const float * restrict xn,
    __global const float * restrict gate,
    __global float * restrict mixed_out,
    __global half * restrict ha_out,
    int n_tok, int E, int hc, float inv_hc)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * E) return;
    const int t = gid / E;
    const int e = gid - t * E;
    const int hc_dim = hc * E;
    __global const float *xp = xn   + (size_t)t * hc_dim + e;
    __global const float *gp = gate + (size_t)t * hc_dim + e;

    float acc = 0.0f;
    for (int s = 0; s < hc; s++) {
        float g = gp[(size_t)s * E];
        float sig = 1.0f / (1.0f + exp(-g));
        acc = fma(xp[(size_t)s * E], sig, acc);
    }
    acc *= inv_hc;
    mixed_out[gid] = acc;
    if (ha_out) ha_out[gid] = convert_half(acc);
}

__kernel void q4_hc_combine(
    __global float * restrict res_hc,
    __global const float * restrict block_out,
    __global const float * restrict inject,
    int n_tok, int E, int hc)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * E) return;
    const int t = gid / E;
    const int e = gid - t * E;
    const float bo = block_out[gid];
    __global float *rp = res_hc + (size_t)t * hc * E + e;
    __global const float *ij = inject + (size_t)t * hc;
    for (int s = 0; s < hc; s++) {
        float sc = 2.0f / (1.0f + exp(-ij[s]));
        rp[(size_t)s * E] = fma(bo, sc, rp[(size_t)s * E]);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void q4_shexp_gate_add(
    __global float * restrict out,
    __global const float * restrict cur,
    __global const float * restrict gate_inp,
    __global const float * restrict sh_out,
    int n_tok, int E)
{
    const int t = (int)get_group_id(0);
    if (t >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const size_t off = (size_t)t * E;
    __global const float *xp = cur + off;
    float sum = 0.0f;
    for (int i = lid; i < E; i += 64)
        sum = fma(gate_inp[i], xp[i], sum);
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_sum[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = 1.0f / (1.0f + exp(-tot));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float sg = slm_sum[0];
    __global float *op = out + off;
    __global const float *sp = sh_out + off;
    for (int i = lid; i < E; i += 64)
        op[i] = fma(sg, sp[i], op[i]);
}

__kernel void q4_qsa_copy_kraw(
    __global const float * restrict idx_k,
    __global float * restrict k_raw,
    int pos0, int n_tok, int ID)
{
    const int gid = (int)get_global_id(0);
    const int total = n_tok * ID;
    if (gid >= total) return;
    k_raw[(size_t)pos0 * ID + (size_t)gid] = idx_k[gid];
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void q4_qsa_pool_norm_rope(
    __global const float * restrict k_raw,
    __global float * restrict k_pool,
    __global const float * restrict w_norm,
    __global const float * restrict inv_freq,
    int b0, int KP, int ID, int r_dim, float eps)
{
    __local float slm_sum[8];
    __local float slm_x[256];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int b     = b0 + (int)get_group_id(0);
    const float inv_kp = 1.0f / (float)KP;

    float ss = 0.0f;
    for (int i = lid; i < ID; i += 64) {
        float acc = 0.0f;
        for (int m = 0; m < KP; m++)
            acc += k_raw[(size_t)(b * KP + m) * ID + i];
        float v = acc * inv_kp;
        slm_x[i] = v;
        ss = fma(v, v, ss);
    }
    float sg_ss = sub_group_reduce_add(ss);
    if (lane == 0) slm_sum[sg_id] = sg_ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = rsqrt(tot / (float)ID + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_rms = slm_sum[0];
    for (int i = lid; i < ID; i += 64)
        slm_x[i] = slm_x[i] * inv_rms * w_norm[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int r2 = r_dim >> 1;
    const float fpos = (float)(b * KP);
    __global float *dst = k_pool + (size_t)b * ID;
    for (int j = lid; j < r2; j += 64) {
        float ang = fpos * inv_freq[j];
        float cs = cos(ang), sn = sin(ang);
        float x0 = slm_x[j], x1 = slm_x[j + r2];
        dst[j]      = x0 * cs - x1 * sn;
        dst[j + r2] = x0 * sn + x1 * cs;
    }
    for (int i = r_dim + lid; i < ID; i += 64)
        dst[i] = slm_x[i];
}

/* ==================== Vision Encoder GPU Kernels ==================== */


