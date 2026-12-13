/* Standard non-XMX attention preparation and FlashAttention kernels. */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_qk_prep(
    __global float *q, int ld_q,
    __global float *k, int ld_k,
    __global const float *v, int ld_v,
    __global const float *q_norm,
    __global const float *k_norm,
    __global const float *ifreq,
    __global half *kc,
    __global half *vc,
    int pos0, int win, int cap_a,
    int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    const int sg_id = (int)get_sub_group_id();       // 0..7
    const int lane  = (int)get_sub_group_local_id(); // 0..7
    const int p     = pos0 + tok;
    const int nc    = D >> 7;                        // D / 128 (1, 2, 4)
    const int h2    = D >> 1;
    const int rd    = (r_dim > 0 && r_dim < D) ? r_dim : D;
    const int r2    = rd >> 1;
    const float inv_d = 1.0f / (float)D;

    if (D == 64) {
        for (int h = sg_id; h < H; h += 8) {
            __global float *qh = q + (size_t)tok * ld_q + (size_t)h * D;
            int i0 = lane * 4, i1 = i0 + 32;
            float4 x0 = vload4(0, qh + i0);
            float4 x1 = vload4(0, qh + i1);
            if (q_norm) {
                float4 s2 = fma(x0, x0, x1 * x1);
                float sum = s2.s0 + s2.s1 + s2.s2 + s2.s3;
                float inv_rms = 1.0f / sqrt(sub_group_reduce_add(sum) * inv_d + eps);
                x0 = (x0 * inv_rms) * vload4(0, q_norm + i0);
                x1 = (x1 * inv_rms) * vload4(0, q_norm + i1);
            }
            if (rd == D) {
                float4 a  = (float)p * vload4(0, ifreq + i0);
                float4 cs = cos(a);
                float4 sn = sin(a);
                vstore4(fma(x0, cs, -x1 * sn), 0, qh + i0);
                vstore4(fma(x0, sn,  x1 * cs), 0, qh + i1);
            } else {
                vstore4(x0, 0, qh + i0);
                vstore4(x1, 0, qh + i1);
                sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
                for (int j = lane; j < r2; j += 8) {
                    float a = (float)p * ifreq[j];
                    float cs = cos(a), sn = sin(a);
                    float y0 = qh[j], y1 = qh[j + r2];
                    qh[j]      = fma(y0, cs, -y1 * sn);
                    qh[j + r2] = fma(y0, sn,  y1 * cs);
                }
            }
        }
        const int slot64 = win > 0 ? (p % cap_a) : p;
        for (int kvh = sg_id; kvh < KV; kvh += 8) {
            __global const float *kh = k + (size_t)tok * ld_k + (size_t)kvh * D;
            __global const float *vh = v + (size_t)tok * ld_v + (size_t)kvh * D;
            int i0 = lane * 4, i1 = i0 + 32;
            float4 k0 = vload4(0, kh + i0);
            float4 k1 = vload4(0, kh + i1);
            if (k_norm) {
                float4 s2 = fma(k0, k0, k1 * k1);
                float sum = s2.s0 + s2.s1 + s2.s2 + s2.s3;
                float inv_rms = 1.0f / sqrt(sub_group_reduce_add(sum) * inv_d + eps);
                k0 = (k0 * inv_rms) * vload4(0, k_norm + i0);
                k1 = (k1 * inv_rms) * vload4(0, k_norm + i1);
            }
            float inv_v_rms = 1.0f;
            float4 v0 = vload4(0, vh + i0);
            float4 v1 = vload4(0, vh + i1);
            if (v_norm) {
                float4 s2 = fma(v0, v0, v1 * v1);
                float vsum = s2.s0 + s2.s1 + s2.s2 + s2.s3;
                inv_v_rms = 1.0f / sqrt(sub_group_reduce_add(vsum) * inv_d + eps);
            }
            const size_t off = ((size_t)slot64 * KV + kvh) * D;
            vstore4(convert_half4(v0 * inv_v_rms), 0, vc + off + i0);
            vstore4(convert_half4(v1 * inv_v_rms), 0, vc + off + i1);
            if (rd == D) {
                float4 a  = (float)p * vload4(0, ifreq + i0);
                float4 cs = cos(a);
                float4 sn = sin(a);
                vstore4(convert_half4(fma(k0, cs, -k1 * sn)), 0, kc + off + i0);
                vstore4(convert_half4(fma(k0, sn,  k1 * cs)), 0, kc + off + i1);
            } else {
                vstore4(convert_half4(k0), 0, kc + off + i0);
                vstore4(convert_half4(k1), 0, kc + off + i1);
                sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
                for (int j = lane; j < r2; j += 8) {
                    float a = (float)p * ifreq[j];
                    float cs = cos(a), sn = sin(a);
                    float y0 = (float)kc[off + j], y1 = (float)kc[off + j + r2];
                    kc[off + j]      = (half)fma(y0, cs, -y1 * sn);
                    kc[off + j + r2] = (half)fma(y0, sn,  y1 * cs);
                }
            }
        }
        return;
    }

    // Normalize and rotate all H query heads (8 heads per iteration across 8 subgroups)
    for (int h = sg_id; h < H; h += 8) {
        __global float *qh = q + (size_t)tok * ld_q + (size_t)h * D;
        float inv_rms = 1.0f;
        if (q_norm) {
            float sum = 0.0f;
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                float8 x0 = vload8(0, qh + i0);
                float8 x1 = vload8(0, qh + i0 + h2);
                float8 s2 = fma(x0, x0, x1 * x1);
                sum += s2.s0 + s2.s1 + s2.s2 + s2.s3 + s2.s4 + s2.s5 + s2.s6 + s2.s7;
            }
            inv_rms = 1.0f / sqrt(sub_group_reduce_add(sum) * inv_d + eps);
        }
        if (rd == D) {
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                int i1 = i0 + h2;
                float8 a  = (float)p * vload8(0, ifreq + i0);
                float8 cs = cos(a);
                float8 sn = sin(a);
                float8 x0 = vload8(0, qh + i0);
                float8 x1 = vload8(0, qh + i1);
                if (q_norm) {
                    x0 = (x0 * inv_rms) * vload8(0, q_norm + i0);
                    x1 = (x1 * inv_rms) * vload8(0, q_norm + i1);
                }
                vstore8(fma(x0, cs, -x1 * sn), 0, qh + i0);
                vstore8(fma(x0, sn,  x1 * cs), 0, qh + i1);
            }
        } else {
            if (q_norm) {
                for (int c = 0; c < nc; c++) {
                    int i0 = c * 64 + lane * 8;
                    int i1 = i0 + h2;
                    vstore8((vload8(0, qh + i0) * inv_rms) * vload8(0, q_norm + i0), 0, qh + i0);
                    vstore8((vload8(0, qh + i1) * inv_rms) * vload8(0, q_norm + i1), 0, qh + i1);
                }
                sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
            }
            for (int base = 0; base < r2; base += 64) {
                int i0 = base + lane * 8;
                if (i0 < r2) {
                    int i1 = i0 + r2;
                    float8 a  = (float)p * vload8(0, ifreq + i0);
                    float8 cs = cos(a);
                    float8 sn = sin(a);
                    float8 x0 = vload8(0, qh + i0);
                    float8 x1 = vload8(0, qh + i1);
                    vstore8(fma(x0, cs, -x1 * sn), 0, qh + i0);
                    vstore8(fma(x0, sn,  x1 * cs), 0, qh + i1);
                }
            }
        }
    }

    // Normalize and rotate all KV heads, then write K and V into circular/linear KV cache
    const int slot = win > 0 ? (p % cap_a) : p;
    for (int kvh = sg_id; kvh < KV; kvh += 8) {
        __global const float *kh = k + (size_t)tok * ld_k + (size_t)kvh * D;
        __global const float *vh = v + (size_t)tok * ld_v + (size_t)kvh * D;
        float inv_rms = 1.0f;
        if (k_norm) {
            float sum = 0.0f;
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                float8 k0 = vload8(0, kh + i0);
                float8 k1 = vload8(0, kh + i0 + h2);
                float8 s2 = fma(k0, k0, k1 * k1);
                sum += s2.s0 + s2.s1 + s2.s2 + s2.s3 + s2.s4 + s2.s5 + s2.s6 + s2.s7;
            }
            inv_rms = 1.0f / sqrt(sub_group_reduce_add(sum) * inv_d + eps);
        }
        float inv_v_rms = 1.0f;
        if (v_norm) {
            float vsum = 0.0f;
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                float8 v0 = vload8(0, vh + i0);
                float8 v1 = vload8(0, vh + i0 + h2);
                float8 s2 = fma(v0, v0, v1 * v1);
                vsum += s2.s0 + s2.s1 + s2.s2 + s2.s3 + s2.s4 + s2.s5 + s2.s6 + s2.s7;
            }
            inv_v_rms = 1.0f / sqrt(sub_group_reduce_add(vsum) * inv_d + eps);
        }
        const size_t off = ((size_t)slot * KV + kvh) * D;
        if (rd == D) {
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                int i1 = i0 + h2;
                float8 a  = (float)p * vload8(0, ifreq + i0);
                float8 cs = cos(a);
                float8 sn = sin(a);
                float8 k0 = vload8(0, kh + i0);
                float8 k1 = vload8(0, kh + i1);
                if (k_norm) {
                    k0 = (k0 * inv_rms) * vload8(0, k_norm + i0);
                    k1 = (k1 * inv_rms) * vload8(0, k_norm + i1);
                }
                vstore8(convert_half8(fma(k0, cs, -k1 * sn)), 0, kc + off + i0);
                vstore8(convert_half8(fma(k0, sn,  k1 * cs)), 0, kc + off + i1);
                vstore8(convert_half8(vload8(0, vh + i0) * inv_v_rms), 0, vc + off + i0);
                vstore8(convert_half8(vload8(0, vh + i1) * inv_v_rms), 0, vc + off + i1);
            }
        } else {
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                int i1 = i0 + h2;
                float8 k0 = vload8(0, kh + i0);
                float8 k1 = vload8(0, kh + i1);
                if (k_norm) {
                    k0 = (k0 * inv_rms) * vload8(0, k_norm + i0);
                    k1 = (k1 * inv_rms) * vload8(0, k_norm + i1);
                }
                vstore8(convert_half8(k0), 0, kc + off + i0);
                vstore8(convert_half8(k1), 0, kc + off + i1);
                vstore8(convert_half8(vload8(0, vh + i0) * inv_v_rms), 0, vc + off + i0);
                vstore8(convert_half8(vload8(0, vh + i1) * inv_v_rms), 0, vc + off + i1);
            }
            sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
            for (int base = 0; base < r2; base += 64) {
                int i0 = base + lane * 8;
                if (i0 < r2) {
                    int i1 = i0 + r2;
                    float8 a  = (float)p * vload8(0, ifreq + i0);
                    float8 cs = cos(a);
                    float8 sn = sin(a);
                    float8 k0 = convert_float8(vload8(0, kc + off + i0));
                    float8 k1 = convert_float8(vload8(0, kc + off + i1));
                    vstore8(convert_half8(fma(k0, cs, -k1 * sn)), 0, kc + off + i0);
                    vstore8(convert_half8(fma(k0, sn,  k1 * cs)), 0, kc + off + i1);
                }
            }
        }
    }
}

/* Causal FlashAttention with Online Softmax, GQA Head-Pair x 2-Token Grouping (32 queries/WG), and SLM KV Tiling.
 * Workgroup = 64 threads (8 sub-groups x 2 query tokens x 2 GQA heads), writing FP16 directly when out_f16 != NULL. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D)
{
    __local half k_slm[2][16][128];
    __local half v_slm[2][16][128];

    const int h_pair = (int)get_group_id(0);
    const int h0     = h_pair * 2;
    const int h1     = h0 + 1 < H ? h0 + 1 : h0;
    const int sg     = (int)get_sub_group_id();       // 0..7
    const int lane   = (int)get_sub_group_local_id(); // 0..7
    const int t_base = (int)get_group_id(1) * 16;
    const int t0     = t_base + sg * 2 + 0;
    const int t1     = t_base + sg * 2 + 1;

    const int kvh = h0 / (H / KV);
    const int i0  = lane * 8;
    const int i1  = i0 + 64;

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + 15 < n_tok) ? (t_base + 15) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    const int p0       = pos0 + (t0 < n_tok ? t0 : n_tok - 1);
    const int k_start0 = win > 0 ? (p0 + 1 - win > 0 ? p0 + 1 - win : 0) : 0;
    const int k_end0   = p0 + 1;

    const int p1       = pos0 + (t1 < n_tok ? t1 : n_tok - 1);
    const int k_start1 = win > 0 ? (p1 + 1 - win > 0 ? p1 + 1 - win : 0) : 0;
    const int k_end1   = p1 + 1;

    half8 q0_0 = 0.0h, q0_1 = 0.0h;
    half8 q1_0 = 0.0h, q1_1 = 0.0h;
    half8 q2_0 = 0.0h, q2_1 = 0.0h;
    half8 q3_0 = 0.0h, q3_1 = 0.0h;
    if (t0 < n_tok) {
        __global const float *qh0 = q + (size_t)t0 * ld_q + (size_t)h0 * D;
        __global const float *qh1 = q + (size_t)t0 * ld_q + (size_t)h1 * D;
        q0_0 = convert_half8(vload8(0, qh0 + i0));
        q0_1 = convert_half8(vload8(0, qh0 + i1));
        q1_0 = convert_half8(vload8(0, qh1 + i0));
        q1_1 = convert_half8(vload8(0, qh1 + i1));
    }
    if (t1 < n_tok) {
        __global const float *qh2 = q + (size_t)t1 * ld_q + (size_t)h0 * D;
        __global const float *qh3 = q + (size_t)t1 * ld_q + (size_t)h1 * D;
        q2_0 = convert_half8(vload8(0, qh2 + i0));
        q2_1 = convert_half8(vload8(0, qh2 + i1));
        q3_0 = convert_half8(vload8(0, qh3 + i0));
        q3_1 = convert_half8(vload8(0, qh3 + i1));
    }

    float8 acc0_0 = 0.0f, acc0_1 = 0.0f;
    float8 acc1_0 = 0.0f, acc1_1 = 0.0f;
    float8 acc2_0 = 0.0f, acc2_1 = 0.0f;
    float8 acc3_0 = 0.0f, acc3_1 = 0.0f;
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    const int k_full_start = win > 0 ? (pos0 + t_wg_max + 1 - win > 0 ? pos0 + t_wg_max + 1 - win : 0) : 0;
    const int k_full_end   = pos0 + t_wg_min + 1;

    int buf = 0;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int ki = sg * 2 + j;
        int k_idx = k_wg_start + ki;
        if (k_idx < k_wg_end) {
            int slot = win > 0 ? (k_idx % cap_a) : k_idx;
            size_t kv_off = ((size_t)slot * KV + kvh) * D;
            vstore8(vload8(0, kc + kv_off + i0), 0, &k_slm[0][ki][i0]);
            vstore8(vload8(0, kc + kv_off + i1), 0, &k_slm[0][ki][i1]);
            vstore8(vload8(0, vc + kv_off + i0), 0, &v_slm[0][ki][i0]);
            vstore8(vload8(0, vc + kv_off + i1), 0, &v_slm[0][ki][i1]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        int next_base = k_base + 16;
        int next_buf  = buf ^ 1;
        if (next_base < k_wg_end) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int ki = sg * 2 + j;
                int k_idx = next_base + ki;
                if (k_idx < k_wg_end) {
                    int slot = win > 0 ? (k_idx % cap_a) : k_idx;
                    size_t kv_off = ((size_t)slot * KV + kvh) * D;
                    vstore8(vload8(0, kc + kv_off + i0), 0, &k_slm[next_buf][ki][i0]);
                    vstore8(vload8(0, kc + kv_off + i1), 0, &k_slm[next_buf][ki][i1]);
                    vstore8(vload8(0, vc + kv_off + i0), 0, &v_slm[next_buf][ki][i0]);
                    vstore8(vload8(0, vc + kv_off + i1), 0, &v_slm[next_buf][ki][i1]);
                }
            }
        }

        if (t0 < n_tok) {
            if (k_base >= k_full_start && k_base + 16 <= k_full_end) {
                #pragma unroll 4
                for (int sub = 0; sub < 16; sub += 4) {
                    float s0[4], s1[4], s2[4], s3[4];
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        half8 k0 = vload8(0, &k_slm[buf][sub + u][i0]);
                        half8 k1 = vload8(0, &k_slm[buf][sub + u][i1]);
                        half8 p0 = fma(q0_0, k0, q0_1 * k1);
                        half4 ph0 = p0.s0123 + p0.s4567;
                        float d0 = (float)(ph0.x + ph0.y) + (float)(ph0.z + ph0.w);

                        half8 p1 = fma(q1_0, k0, q1_1 * k1);
                        half4 ph1 = p1.s0123 + p1.s4567;
                        float d1 = (float)(ph1.x + ph1.y) + (float)(ph1.z + ph1.w);

                        half8 p2 = fma(q2_0, k0, q2_1 * k1);
                        half4 ph2 = p2.s0123 + p2.s4567;
                        float d2 = (float)(ph2.x + ph2.y) + (float)(ph2.z + ph2.w);

                        half8 p3 = fma(q3_0, k0, q3_1 * k1);
                        half4 ph3 = p3.s0123 + p3.s4567;
                        float d3 = (float)(ph3.x + ph3.y) + (float)(ph3.z + ph3.w);

                        s0[u] = sub_group_reduce_add(d0) * scale;
                        s1[u] = sub_group_reduce_add(d1) * scale;
                        s2[u] = sub_group_reduce_add(d2) * scale;
                        s3[u] = sub_group_reduce_add(d3) * scale;
                    }
                    float m0_new = fmax(m0, fmax(fmax(s0[0], s0[1]), fmax(s0[2], s0[3])));
                    float alpha0 = native_exp(m0 - m0_new);
                    float b0_0 = native_exp(s0[0] - m0_new), b0_1 = native_exp(s0[1] - m0_new);
                    float b0_2 = native_exp(s0[2] - m0_new), b0_3 = native_exp(s0[3] - m0_new);
                    l0 = l0 * alpha0 + (b0_0 + b0_1 + b0_2 + b0_3);
                    m0 = m0_new;

                    float m1_new = fmax(m1, fmax(fmax(s1[0], s1[1]), fmax(s1[2], s1[3])));
                    float alpha1 = native_exp(m1 - m1_new);
                    float b1_0 = native_exp(s1[0] - m1_new), b1_1 = native_exp(s1[1] - m1_new);
                    float b1_2 = native_exp(s1[2] - m1_new), b1_3 = native_exp(s1[3] - m1_new);
                    l1 = l1 * alpha1 + (b1_0 + b1_1 + b1_2 + b1_3);
                    m1 = m1_new;

                    float m2_new = fmax(m2, fmax(fmax(s2[0], s2[1]), fmax(s2[2], s2[3])));
                    float alpha2 = native_exp(m2 - m2_new);
                    float b2_0 = native_exp(s2[0] - m2_new), b2_1 = native_exp(s2[1] - m2_new);
                    float b2_2 = native_exp(s2[2] - m2_new), b2_3 = native_exp(s2[3] - m2_new);
                    l2 = l2 * alpha2 + (b2_0 + b2_1 + b2_2 + b2_3);
                    m2 = m2_new;

                    float m3_new = fmax(m3, fmax(fmax(s3[0], s3[1]), fmax(s3[2], s3[3])));
                    float alpha3 = native_exp(m3 - m3_new);
                    float b3_0 = native_exp(s3[0] - m3_new), b3_1 = native_exp(s3[1] - m3_new);
                    float b3_2 = native_exp(s3[2] - m3_new), b3_3 = native_exp(s3[3] - m3_new);
                    l3 = l3 * alpha3 + (b3_0 + b3_1 + b3_2 + b3_3);
                    m3 = m3_new;

                    float8 v0 = convert_float8(vload8(0, &v_slm[buf][sub + 0][i0]));
                    float8 v1 = convert_float8(vload8(0, &v_slm[buf][sub + 0][i1]));
                    acc0_0 = fma(acc0_0, alpha0, v0 * b0_0); acc0_1 = fma(acc0_1, alpha0, v1 * b0_0);
                    acc1_0 = fma(acc1_0, alpha1, v0 * b1_0); acc1_1 = fma(acc1_1, alpha1, v1 * b1_0);
                    acc2_0 = fma(acc2_0, alpha2, v0 * b2_0); acc2_1 = fma(acc2_1, alpha2, v1 * b2_0);
                    acc3_0 = fma(acc3_0, alpha3, v0 * b3_0); acc3_1 = fma(acc3_1, alpha3, v1 * b3_0);

                    v0 = convert_float8(vload8(0, &v_slm[buf][sub + 1][i0]));
                    v1 = convert_float8(vload8(0, &v_slm[buf][sub + 1][i1]));
                    acc0_0 = fma(v0, b0_1, acc0_0); acc0_1 = fma(v1, b0_1, acc0_1);
                    acc1_0 = fma(v0, b1_1, acc1_0); acc1_1 = fma(v1, b1_1, acc1_1);
                    acc2_0 = fma(v0, b2_1, acc2_0); acc2_1 = fma(v1, b2_1, acc2_1);
                    acc3_0 = fma(v0, b3_1, acc3_0); acc3_1 = fma(v1, b3_1, acc3_1);

                    v0 = convert_float8(vload8(0, &v_slm[buf][sub + 2][i0]));
                    v1 = convert_float8(vload8(0, &v_slm[buf][sub + 2][i1]));
                    acc0_0 = fma(v0, b0_2, acc0_0); acc0_1 = fma(v1, b0_2, acc0_1);
                    acc1_0 = fma(v0, b1_2, acc1_0); acc1_1 = fma(v1, b1_2, acc1_1);
                    acc2_0 = fma(v0, b2_2, acc2_0); acc2_1 = fma(v1, b2_2, acc2_1);
                    acc3_0 = fma(v0, b3_2, acc3_0); acc3_1 = fma(v1, b3_2, acc3_1);

                    v0 = convert_float8(vload8(0, &v_slm[buf][sub + 3][i0]));
                    v1 = convert_float8(vload8(0, &v_slm[buf][sub + 3][i1]));
                    acc0_0 = fma(v0, b0_3, acc0_0); acc0_1 = fma(v1, b0_3, acc0_1);
                    acc1_0 = fma(v0, b1_3, acc1_0); acc1_1 = fma(v1, b1_3, acc1_1);
                    acc2_0 = fma(v0, b2_3, acc2_0); acc2_1 = fma(v1, b2_3, acc2_1);
                    acc3_0 = fma(v0, b3_3, acc3_0); acc3_1 = fma(v1, b3_3, acc3_1);
                }
            } else {
                int count = k_wg_end - k_base < 16 ? k_wg_end - k_base : 16;
                for (int ki = 0; ki < count; ki++) {
                    int k_idx = k_base + ki;
                    float8 k0 = convert_float8(vload8(0, &k_slm[buf][ki][i0]));
                    float8 k1 = convert_float8(vload8(0, &k_slm[buf][ki][i1]));
                    float8 v0 = convert_float8(vload8(0, &v_slm[buf][ki][i0]));
                    float8 v1 = convert_float8(vload8(0, &v_slm[buf][ki][i1]));

                    if (k_idx >= k_start0 && k_idx < k_end0) {
                        float8 fq0_0 = convert_float8(q0_0), fq0_1 = convert_float8(q0_1);
                        float d0 = dot(fq0_0.s0123, k0.s0123) + dot(fq0_0.s4567, k0.s4567) +
                                   dot(fq0_1.s0123, k1.s0123) + dot(fq0_1.s4567, k1.s4567);
                        float8 fq1_0 = convert_float8(q1_0), fq1_1 = convert_float8(q1_1);
                        float d1 = dot(fq1_0.s0123, k0.s0123) + dot(fq1_0.s4567, k0.s4567) +
                                   dot(fq1_1.s0123, k1.s0123) + dot(fq1_1.s4567, k1.s4567);
                        float score0 = sub_group_reduce_add(d0) * scale;
                        float score1 = sub_group_reduce_add(d1) * scale;

                        float m0_new = score0 > m0 ? score0 : m0;
                        float alpha0 = native_exp(m0 - m0_new);
                        float beta0  = native_exp(score0 - m0_new);
                        l0 = l0 * alpha0 + beta0;
                        m0 = m0_new;

                        float m1_new = score1 > m1 ? score1 : m1;
                        float alpha1 = native_exp(m1 - m1_new);
                        float beta1  = native_exp(score1 - m1_new);
                        l1 = l1 * alpha1 + beta1;
                        m1 = m1_new;

                        acc0_0 = fma(acc0_0, alpha0, v0 * beta0); acc0_1 = fma(acc0_1, alpha0, v1 * beta0);
                        acc1_0 = fma(acc1_0, alpha1, v0 * beta1); acc1_1 = fma(acc1_1, alpha1, v1 * beta1);
                    }
                    if (t1 < n_tok && k_idx >= k_start1 && k_idx < k_end1) {
                        float8 fq2_0 = convert_float8(q2_0), fq2_1 = convert_float8(q2_1);
                        float d2 = dot(fq2_0.s0123, k0.s0123) + dot(fq2_0.s4567, k0.s4567) +
                                   dot(fq2_1.s0123, k1.s0123) + dot(fq2_1.s4567, k1.s4567);
                        float8 fq3_0 = convert_float8(q3_0), fq3_1 = convert_float8(q3_1);
                        float d3 = dot(fq3_0.s0123, k0.s0123) + dot(fq3_0.s4567, k0.s4567) +
                                   dot(fq3_1.s0123, k1.s0123) + dot(fq3_1.s4567, k1.s4567);
                        float score2 = sub_group_reduce_add(d2) * scale;
                        float score3 = sub_group_reduce_add(d3) * scale;

                        float m2_new = score2 > m2 ? score2 : m2;
                        float alpha2 = native_exp(m2 - m2_new);
                        float beta2  = native_exp(score2 - m2_new);
                        l2 = l2 * alpha2 + beta2;
                        m2 = m2_new;

                        float m3_new = score3 > m3 ? score3 : m3;
                        float alpha3 = native_exp(m3 - m3_new);
                        float beta3  = native_exp(score3 - m3_new);
                        l3 = l3 * alpha3 + beta3;
                        m3 = m3_new;

                        acc2_0 = fma(acc2_0, alpha2, v0 * beta2); acc2_1 = fma(acc2_1, alpha2, v1 * beta2);
                        acc3_0 = fma(acc3_0, alpha3, v0 * beta3); acc3_1 = fma(acc3_1, alpha3, v1 * beta3);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        buf = next_buf;
    }

    if (t0 < n_tok) {
        float inv_l0 = l0 > 0.0f ? native_recip(l0) : 0.0f;
        float sc0    = gate ? (inv_l0 * native_recip(1.0f + native_exp(-gate[(size_t)t0 * ld_gate + h0]))) : inv_l0;

        float inv_l1 = l1 > 0.0f ? native_recip(l1) : 0.0f;
        float sc1    = gate ? (inv_l1 * native_recip(1.0f + native_exp(-gate[(size_t)t0 * ld_gate + h1]))) : inv_l1;

        if (out_f16) {
            __global half *out_h0 = out_f16 + (size_t)t0 * ld_out + (size_t)h0 * D;
            vstore8(convert_half8(acc0_0 * sc0), 0, out_h0 + i0);
            vstore8(convert_half8(acc0_1 * sc0), 0, out_h0 + i1);
            if (h1 != h0) {
                __global half *out_h1 = out_f16 + (size_t)t0 * ld_out + (size_t)h1 * D;
                vstore8(convert_half8(acc1_0 * sc1), 0, out_h1 + i0);
                vstore8(convert_half8(acc1_1 * sc1), 0, out_h1 + i1);
            }
        } else {
            __global float *out_h0 = out + (size_t)t0 * ld_out + (size_t)h0 * D;
            vstore8(acc0_0 * sc0, 0, out_h0 + i0);
            vstore8(acc0_1 * sc0, 0, out_h0 + i1);
            if (h1 != h0) {
                __global float *out_h1 = out + (size_t)t0 * ld_out + (size_t)h1 * D;
                vstore8(acc1_0 * sc1, 0, out_h1 + i0);
                vstore8(acc1_1 * sc1, 0, out_h1 + i1);
            }
        }
    }
    if (t1 < n_tok) {
        float inv_l2 = l2 > 0.0f ? native_recip(l2) : 0.0f;
        float sc2    = gate ? (inv_l2 * native_recip(1.0f + native_exp(-gate[(size_t)t1 * ld_gate + h0]))) : inv_l2;

        float inv_l3 = l3 > 0.0f ? native_recip(l3) : 0.0f;
        float sc3    = gate ? (inv_l3 * native_recip(1.0f + native_exp(-gate[(size_t)t1 * ld_gate + h1]))) : inv_l3;

        if (out_f16) {
            __global half *out_h2 = out_f16 + (size_t)t1 * ld_out + (size_t)h0 * D;
            vstore8(convert_half8(acc2_0 * sc2), 0, out_h2 + i0);
            vstore8(convert_half8(acc2_1 * sc2), 0, out_h2 + i1);
            if (h1 != h0) {
                __global half *out_h3 = out_f16 + (size_t)t1 * ld_out + (size_t)h1 * D;
                vstore8(convert_half8(acc3_0 * sc3), 0, out_h3 + i0);
                vstore8(convert_half8(acc3_1 * sc3), 0, out_h3 + i1);
            }
        } else {
            __global float *out_h2 = out + (size_t)t1 * ld_out + (size_t)h0 * D;
            vstore8(acc2_0 * sc2, 0, out_h2 + i0);
            vstore8(acc2_1 * sc2, 0, out_h2 + i1);
            if (h1 != h0) {
                __global float *out_h3 = out + (size_t)t1 * ld_out + (size_t)h1 * D;
                vstore8(acc3_0 * sc3, 0, out_h3 + i0);
                vstore8(acc3_1 * sc3, 0, out_h3 + i1);
            }
        }
    }
}

/* Generalized Causal FlashAttention for D = 64..512 (D % 64 == 0) with optional NULL gate.
 * Workgroup = 64 threads (8 sub-groups x 8 lanes): 1 head x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_gen(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D)
{
    __local half k_slm[16][512];
    __local half v_slm[16][512];

    const int h      = (int)get_group_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int lid    = sg * 8 + lane;
    const int t_base = (int)get_group_id(1) * 8;
    const int t      = t_base + sg;
    const int kvh    = h / (H / KV);
    const int nc     = D >> 6; /* chunks of 64 elements (8 lanes * 8 floats) */

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + 7 < n_tok) ? (t_base + 7) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    const int p       = pos0 + (t < n_tok ? t : n_tok - 1);
    const int k_start = win > 0 ? (p + 1 - win > 0 ? p + 1 - win : 0) : 0;
    const int k_end   = p + 1;

    half8 qv[8];
    float8 acc[8];
    for (int c = 0; c < 8; c++) { qv[c] = (half8)(0.0h); acc[c] = (float8)(0.0f); }
    if (t < n_tok) {
        __global const float *qh = q + (size_t)t * ld_q + (size_t)h * D;
        for (int c = 0; c < nc; c++)
            qv[c] = convert_half8(vload8(0, qh + c * 64 + lane * 8));
    }

    float m = -INFINITY, l = 0.0f;
    const int n_chunks = D >> 3;
    for (int k_lo = k_wg_start; k_lo < k_wg_end; k_lo += 16) {
        const int tile_len = k_wg_end - k_lo < 16 ? k_wg_end - k_lo : 16;
        for (int idx = lid; idx < tile_len * n_chunks; idx += 64) {
            int ki = idx / n_chunks;
            int ch = idx - ki * n_chunks;
            int slot = win > 0 ? ((k_lo + ki) % cap_a) : (k_lo + ki);
            const size_t off = ((size_t)slot * KV + kvh) * D + (size_t)ch * 8;
            vstore8(vload8(0, kc + off), 0, &k_slm[ki][ch * 8]);
            vstore8(vload8(0, vc + off), 0, &v_slm[ki][ch * 8]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t < n_tok) {
            for (int ki = 0; ki < tile_len; ki++) {
                int kp = k_lo + ki;
                if (kp < k_start || kp >= k_end) continue;
                float part = 0.0f;
                for (int c = 0; c < nc; c++) {
                    float8 p8 = convert_float8(qv[c]) * convert_float8(vload8(0, &k_slm[ki][c * 64 + lane * 8]));
                    part += p8.s0 + p8.s1 + p8.s2 + p8.s3 + p8.s4 + p8.s5 + p8.s6 + p8.s7;
                }
                float s = sub_group_reduce_add(part) * scale;
                float m_new = fmax(m, s);
                float sp = native_exp(m - m_new);
                float pv = native_exp(s - m_new);
                l = l * sp + pv;
                m = m_new;
                for (int c = 0; c < nc; c++)
                    acc[c] = fma(convert_float8(vload8(0, &v_slm[ki][c * 64 + lane * 8])), pv, acc[c] * sp);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (t < n_tok) {
        float inv_l = l > 0.0f ? native_recip(l) : 0.0f;
        float sc_base = (gate && ld_gate == H) ? (inv_l * native_recip(1.0f + native_exp(-gate[(size_t)t * ld_gate + h]))) : inv_l;
        int elem_gate = (gate && ld_gate > H);
        __global const float *gptr = elem_gate ? (gate + (size_t)t * ld_gate + (size_t)h * 2 * D + D) : 0;
        if (out_f16) {
            __global half *oh = out_f16 + (size_t)t * ld_out + (size_t)h * D;
            for (int c = 0; c < nc; c++) {
                float8 ov = acc[c] * sc_base;
                if (elem_gate) ov *= native_recip(1.0f + native_exp(-vload8(0, gptr + c * 64 + lane * 8)));
                vstore8(convert_half8(ov), 0, oh + c * 64 + lane * 8);
            }
        } else {
            __global float *of = out + (size_t)t * ld_out + (size_t)h * D;
            for (int c = 0; c < nc; c++) {
                float8 ov = acc[c] * sc_base;
                if (elem_gate) ov *= native_recip(1.0f + native_exp(-vload8(0, gptr + c * 64 + lane * 8)));
                vstore8(ov, 0, of + c * 64 + lane * 8);
            }
        }
    }
}

/* ---------- TurboQuant (TQ4) GPU kernels ---------- */
__constant float TQ4_CENTROIDS[16] = {
    -2.73316633f, -2.06967329f, -1.61873319f, -1.25688789f,
    -0.94292430f, -0.65724577f, -0.38839055f, -0.12852205f,
     0.12852205f,  0.38839055f,  0.65724577f,  0.94292430f,
     1.25688789f,  1.61873319f,  2.06967329f,  2.73316633f
};
__constant float TQ4_BOUNDS[15] = {
    -2.40141981f, -1.84420324f, -1.43781054f, -1.09990609f,
    -0.80008503f, -0.52281816f, -0.25845630f,  0.00000000f,
     0.25845630f,  0.52281816f,  0.80008503f,  1.09990609f,
     1.43781054f,  1.84420324f,  2.40141981f
};

inline uint tq4_splitmix32(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
    return (uint)(x ^ (x >> 31));
}

inline float tq4_sign_at(int layer, int kvh, int d) {
    ulong seed = ((ulong)(uint)layer << 32) | (ulong)(uint)kvh;
    uint block_base = (uint)(d & ~31);
    uint mask = tq4_splitmix32(seed ^ ((ulong)block_base * 0x9e3779b97f4a7c15ul));
    return ((mask >> (d & 31)) & 1u) ? -1.0f : 1.0f;
}

inline void tq4_fwht_slm(__local float *buf, int D, int lane) {
    for (int h = 1; h < D; h <<= 1) {
        int half_pairs = D >> 1;
        for (int p = lane; p < half_pairs; p += 8) {
            int blk = p / h;
            int j = blk * (h << 1) + (p % h);
            float a = buf[j];
            float b = buf[j + h];
            buf[j]     = a + b;
            buf[j + h] = a - b;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_sqrt = rsqrt((float)D);
    for (int d = lane; d < D; d += 8) buf[d] *= inv_sqrt;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
}

inline uchar tq4_quant_scalar(float z) {
    int idx = 0;
    if (z >= TQ4_BOUNDS[7])       idx += 8;
    if (z >= TQ4_BOUNDS[idx + 3]) idx += 4;
    if (z >= TQ4_BOUNDS[idx + 1]) idx += 2;
    if (z >= TQ4_BOUNDS[idx])     idx += 1;
    return (uchar)idx;
}

inline void tq4_pack_slm(__local const float *buf, __global uchar *dst, int D, int lane) {
    float s2 = 0.0f;
    for (int d = lane; d < D; d += 8) {
        float x = buf[d];
        s2 += x * x;
    }
    float sum_sq = sub_group_reduce_add(s2);
    half scale_h = (half)sqrt(sum_sq / (float)D);
    float scale_v = (float)scale_h;
    if (lane == 0) *((__global half *)(dst + (D >> 1))) = scale_h;
    if (scale_v == 0.0f) {
        for (int b = lane; b < (D >> 1); b += 8) dst[b] = 0;
        return;
    }
    float inv_rms = native_recip(scale_v);
    for (int b = 0; b < D; b += 32) {
        for (int j = lane; j < 16; j += 8) {
            uchar q0 = tq4_quant_scalar(buf[b + j] * inv_rms);
            uchar q1 = tq4_quant_scalar(buf[b + 16 + j] * inv_rms);
            dst[(b >> 1) + j] = (uchar)(q0 | (q1 << 4));
        }
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_qk_prep_tq4(
    __global float *q, int ld_q,
    __global float *k, int ld_k,
    __global const float *v, int ld_v,
    __global const float *q_norm,
    __global const float *k_norm,
    __global const float *ifreq,
    __global uchar *kc,
    __global uchar *vc,
    int pos0, int win, int cap_a,
    int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim, int layer)
{
    __local float smem[8][512];
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    const int sg_id = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int p     = pos0 + tok;
    const int rd    = (r_dim > 0 && r_dim < D) ? r_dim : D;
    const int r2    = rd >> 1;
    const float inv_d = 1.0f / (float)D;
    const size_t hb = (size_t)(D >> 1) + 2u;

    for (int h = sg_id; h < H; h += 8) {
        __global float *qh = q + (size_t)tok * ld_q + (size_t)h * D;
        float inv_rms = 1.0f;
        if (q_norm) {
            float sum = 0.0f;
            for (int d = lane; d < D; d += 8) {
                float x = qh[d];
                sum += x * x;
            }
            inv_rms = rsqrt(sub_group_reduce_add(sum) * inv_d + eps);
        }
        for (int d = lane; d < D; d += 8) {
            float x = qh[d];
            if (q_norm) x = (x * inv_rms) * q_norm[d];
            smem[sg_id][d] = x;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = lane; j < r2; j += 8) {
            float a = (float)p * ifreq[j];
            float cs = cos(a), sn = sin(a);
            float y0 = smem[sg_id][j], y1 = smem[sg_id][j + r2];
            smem[sg_id][j]      = fma(y0, cs, -y1 * sn);
            smem[sg_id][j + r2] = fma(y0, sn,  y1 * cs);
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        for (int d = lane; d < D; d += 8) qh[d] = smem[sg_id][d];
    }

    const int slot = win > 0 ? (p % cap_a) : p;
    for (int kvh = sg_id; kvh < KV; kvh += 8) {
        __global const float *kh = k + (size_t)tok * ld_k + (size_t)kvh * D;
        __global const float *vh = v + (size_t)tok * ld_v + (size_t)kvh * D;
        float inv_v_rms = 1.0f;
        if (v_norm) {
            float vsum = 0.0f;
            for (int d = lane; d < D; d += 8) {
                float x = vh[d];
                vsum += x * x;
            }
            inv_v_rms = rsqrt(sub_group_reduce_add(vsum) * inv_d + eps);
        }
        for (int d = lane; d < D; d += 8)
            smem[sg_id][d] = (vh[d] * inv_v_rms) * tq4_sign_at(layer, kvh, d);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        tq4_fwht_slm(smem[sg_id], D, lane);
        tq4_pack_slm(smem[sg_id], vc + ((size_t)slot * KV + kvh) * hb, D, lane);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);

        float inv_k_rms = 1.0f;
        if (k_norm) {
            float ksum = 0.0f;
            for (int d = lane; d < D; d += 8) {
                float x = kh[d];
                ksum += x * x;
            }
            inv_k_rms = rsqrt(sub_group_reduce_add(ksum) * inv_d + eps);
        }
        for (int d = lane; d < D; d += 8) {
            float x = kh[d];
            if (k_norm) x = (x * inv_k_rms) * k_norm[d];
            smem[sg_id][d] = x;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = lane; j < r2; j += 8) {
            float a = (float)p * ifreq[j];
            float cs = cos(a), sn = sin(a);
            float y0 = smem[sg_id][j], y1 = smem[sg_id][j + r2];
            smem[sg_id][j]      = fma(y0, cs, -y1 * sn);
            smem[sg_id][j + r2] = fma(y0, sn,  y1 * cs);
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        for (int d = lane; d < D; d += 8) smem[sg_id][d] *= tq4_sign_at(layer, kvh, d);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        tq4_fwht_slm(smem[sg_id], D, lane);
        tq4_pack_slm(smem[sg_id], kc + ((size_t)slot * KV + kvh) * hb, D, lane);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_tq4(
    __global const float *q, int ld_q,
    __global const uchar *kc,
    __global const uchar *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D, int layer)
{
    __local float smem[8][512];
    const int h     = (int)get_group_id(0);
    const int sg_id = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int t     = (int)get_group_id(1) * 8 + sg_id;
    if (h >= H || t >= n_tok) return;

    const int kvh = h / (H / KV);
    const size_t hb = (size_t)(D >> 1) + 2u;
    const int qpos = pos0 + t;
    const int kp_start = (win > 0 && qpos + 1 > win) ? (qpos + 1 - win) : 0;
    const int kp_end = qpos + 1;

    __global const float *qh = q + (size_t)t * ld_q + (size_t)h * D;
    for (int d = lane; d < D; d += 8)
        smem[sg_id][d] = qh[d] * tq4_sign_at(layer, kvh, d);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    tq4_fwht_slm(smem[sg_id], D, lane);

    float acc[64];
    for (int i = 0; i < 64; i++) acc[i] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const int n_blk = D >> 5;

    for (int kp = kp_start; kp < kp_end; kp++) {
        const int slot = win > 0 ? (kp % cap_a) : kp;
        __global const uchar *kp_ptr = kc + ((size_t)slot * KV + kvh) * hb;
        __global const uchar *vp_ptr = vc + ((size_t)slot * KV + kvh) * hb;
        float k_sc = (float)(*((__global const half *)(kp_ptr + (D >> 1))));
        float v_sc = (float)(*((__global const half *)(vp_ptr + (D >> 1))));

        float dot = 0.0f;
        for (int b = 0; b < n_blk; b++) {
            int base = b * 32;
            for (int j = lane; j < 16; j += 8) {
                uchar byte = kp_ptr[(b << 4) + j];
                dot += smem[sg_id][base + j]      * TQ4_CENTROIDS[byte & 0x0Fu];
                dot += smem[sg_id][base + 16 + j] * TQ4_CENTROIDS[byte >> 4];
            }
        }
        float sc = sub_group_reduce_add(dot) * k_sc * scale;
        float m_new = fmax(m, sc);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float w = exp(sc - m_new);
        l = l * alpha + w;
        m = m_new;

        float wv = w * v_sc;
        int ai = 0;
        for (int b = 0; b < n_blk; b++) {
            for (int j = lane; j < 16; j += 8) {
                uchar byte = vp_ptr[(b << 4) + j];
                acc[ai]     = fma(acc[ai],     alpha, wv * TQ4_CENTROIDS[byte & 0x0Fu]);
                acc[ai + 1] = fma(acc[ai + 1], alpha, wv * TQ4_CENTROIDS[byte >> 4]);
                ai += 2;
            }
        }
    }

    float inv_l = l > 0.0f ? native_recip(l) : 0.0f;
    {
        int ai = 0;
        for (int b = 0; b < n_blk; b++) {
            int base = b * 32;
            for (int j = lane; j < 16; j += 8) {
                smem[sg_id][base + j]      = acc[ai]     * inv_l;
                smem[sg_id][base + 16 + j] = acc[ai + 1] * inv_l;
                ai += 2;
            }
        }
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    tq4_fwht_slm(smem[sg_id], D, lane);

    float sg_gate = (gate && ld_gate == H) ? native_recip(1.0f + native_exp(-gate[(size_t)t * ld_gate + h])) : 1.0f;
    int elem_gate = (gate && ld_gate > H);
    __global const float *gptr = elem_gate ? (gate + (size_t)t * ld_gate + (size_t)h * 2 * D + D) : 0;
    if (out_f16) {
        __global half *oh = out_f16 + (size_t)t * ld_out + (size_t)h * D;
        for (int d = lane; d < D; d += 8) {
            float ov = smem[sg_id][d] * tq4_sign_at(layer, kvh, d) * sg_gate;
            if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d]));
            oh[d] = (half)ov;
        }
    } else {
        __global float *of = out + (size_t)t * ld_out + (size_t)h * D;
        for (int d = lane; d < D; d += 8) {
            float ov = smem[sg_id][d] * tq4_sign_at(layer, kvh, d) * sg_gate;
            if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d]));
            of[d] = ov;
        }
    }
}



