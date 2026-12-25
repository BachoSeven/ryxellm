/* Elementwise, normalization, quantization, conv, GDN, hadamard, HC, QSA, and Inkling kernels. */

__kernel void head_softcap(__global float *logits, int vocab, int n_tok, float cap) {
    const int r = (int)get_global_id(0), t = (int)get_global_id(1);
    if (r < vocab && t < n_tok) {
        const size_t i = (size_t)t * vocab + r;
        logits[i] = cap * tanh(logits[i] / cap);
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

/* Register-first subgroup-16 Walsh-Hadamard 1024 + Q8_128 quantization from FP16 activations.
 * local_size = 128 (8 subgroups of 16), 1 block of 1024 cols per WG, 1 SLM barrier. */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hadamard1024_f16_q8(
    __global const half * restrict src,
    __global uchar * restrict dst_qa,
    __global const char * restrict sign,
    int ld_src, int qstride_bytes,
    int nk, int rep, int hd)
{
    __local float smem[1024];
    const int blk_idx = (int)get_group_id(0);
    const int t       = (int)get_group_id(1);
    const int sg_id   = get_sub_group_id();
    const int lane    = get_sub_group_local_id();
    const int col     = blk_idx * 1024 + sg_id * 128 + lane * 8;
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
    had1024_sg16_q8_128(v, smem, sg_id, lane, dst_qa + (size_t)t * qstride_bytes + (size_t)blk_idx * 1056);
}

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


