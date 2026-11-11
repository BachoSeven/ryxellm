#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

// =========================================================================
// 1. BASELINE KERNEL (Direct copy from src/gpu.cl)
// =========================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_baseline(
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
        float g0_val = gate[(size_t)t0 * ld_gate + h0];
        float sc0    = inv_l0 * native_recip(1.0f + native_exp(-g0_val));

        float inv_l1 = l1 > 0.0f ? native_recip(l1) : 0.0f;
        float g1_val = gate[(size_t)t0 * ld_gate + h1];
        float sc1    = inv_l1 * native_recip(1.0f + native_exp(-g1_val));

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
        float g2_val = gate[(size_t)t1 * ld_gate + h0];
        float sc2    = inv_l2 * native_recip(1.0f + native_exp(-g2_val));

        float inv_l3 = l3 > 0.0f ? native_recip(l3) : 0.0f;
        float g3_val = gate[(size_t)t1 * ld_gate + h1];
        float sc3    = inv_l3 * native_recip(1.0f + native_exp(-g3_val));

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

// =========================================================================
// 2. HARDWARE SYSTOLIC XMX (DPAS) FLASHATTENTION KERNEL (16-Key Tiled)
// =========================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_xmx(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D)
{
    // Double-buffered SLM for 16 K & V vectors
    __local half k_slm[2][16][128];
    __local half v_slm[2][16][128];

    // SLM staging for 64 queries (8 subgroups x 8 queries x 64 uints)
    __local uint slm_q[8][8][64];

    const int kvh = (int)get_group_id(0); // 0..KV-1
    const int t_base = (int)get_group_id(1) * 16;
    const int sg_id = (int)get_sub_group_id();       // 0..7
    const int lane  = (int)get_sub_group_local_id(); // 0..7

    // Map 8 subgroups to: 4 query heads x 2 token chunks (tokens 0..7 or 8..15)
    const int grp_head = sg_id & 3; // 0..3
    const int h = kvh * 4 + grp_head;
    const int tok_half = sg_id >> 2; // 0 or 1
    const int tok_base = t_base + tok_half * 8;

    // Load Q into slm_q once
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            __global const float *qh = q + (size_t)t * ld_q + (size_t)h * D;
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                int d = u * 16 + lane * 2;
                float v0 = qh[d + 0];
                float v1 = qh[d + 1];
                slm_q[sg_id][r][u * 8 + lane] = as_uint(convert_half2((float2)(v0, v1)));
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                slm_q[sg_id][r][u * 8 + lane] = 0u;
            }
        }
    }

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + 15 < n_tok) ? (t_base + 15) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    // Running softmax state for each of the 8 queries in this subgroup
    float m_curr[8];
    float l_curr[8];
    float8 out_acc[8][2]; // 8 queries x 16 floats (across lane=8 lanes -> 128 dimensions!)
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        m_curr[r] = -INFINITY;
        l_curr[r] = 0.0f;
        out_acc[r][0] = 0.0f;
        out_acc[r][1] = 0.0f;
    }

    // Prefetch tile 0 of K and V
    int buf = 0;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int ki = sg_id * 2 + j;
        int k_idx = k_wg_start + ki;
        if (k_idx < k_wg_end) {
            int slot = win > 0 ? (k_idx % cap_a) : k_idx;
            size_t kv_off = ((size_t)slot * KV + kvh) * D;
            vstore8(vload8(0, kc + kv_off + lane * 8), 0, &k_slm[0][ki][lane * 8]);
            vstore8(vload8(0, kc + kv_off + lane * 8 + 64), 0, &k_slm[0][ki][lane * 8 + 64]);
            vstore8(vload8(0, vc + kv_off + lane * 8), 0, &v_slm[0][ki][lane * 8]);
            vstore8(vload8(0, vc + kv_off + lane * 8 + 64), 0, &v_slm[0][ki][lane * 8 + 64]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Main FlashAttention Loop over Keys (16-key tiles)
    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        int next_base = k_base + 16;
        int next_buf  = buf ^ 1;
        if (next_base < k_wg_end) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int ki = sg_id * 2 + j;
                int k_idx = next_base + ki;
                if (k_idx < k_wg_end) {
                    int slot = win > 0 ? (k_idx % cap_a) : k_idx;
                    size_t kv_off = ((size_t)slot * KV + kvh) * D;
                    vstore8(vload8(0, kc + kv_off + lane * 8), 0, &k_slm[next_buf][ki][lane * 8]);
                    vstore8(vload8(0, kc + kv_off + lane * 8 + 64), 0, &k_slm[next_buf][ki][lane * 8 + 64]);
                    vstore8(vload8(0, vc + kv_off + lane * 8), 0, &v_slm[next_buf][ki][lane * 8]);
                    vstore8(vload8(0, vc + kv_off + lane * 8 + 64), 0, &v_slm[next_buf][ki][lane * 8 + 64]);
                }
            }
        }

        // Pipelined DPAS Q · K^T for both halves p=0 and p=1 sharing a_val loads
        float8 acc0 = 0.0f;
        float8 acc1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int8 a_val;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                ((uint *)&a_val)[r] = slm_q[sg_id][r][s * 8 + lane];
            }

            int8 b_val0 = as_int8(vload8(0, (__local const uint *)&k_slm[buf][lane + 0][s * 16]));
            int8 b_val1 = as_int8(vload8(0, (__local const uint *)&k_slm[buf][lane + 8][s * 16]));

            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a_val, b_val0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a_val, b_val1, acc1);
        }

        // Process half 0 (keys 0..7) and half 1 (keys 8..15)
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            float8 acc = p == 0 ? acc0 : acc1;
            int key_idx = k_base + 8 * p + lane;
            float p_weights[8];

            // Online Softmax step
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int t = tok_base + r;
                int p_tok = pos0 + t;
                int k_start = (win > 0 && p_tok + 1 > win) ? p_tok + 1 - win : 0;
                int k_end   = p_tok + 1;

                float s_val = ((float *)&acc)[r] * scale;
                if (key_idx < k_start || key_idx >= k_end || t >= n_tok) {
                    s_val = -INFINITY;
                }

                float row_m = sub_group_reduce_max(s_val);
                if (row_m > -INFINITY) {
                    float m_new = fmax(m_curr[r], row_m);
                    float alpha = native_exp(m_curr[r] - m_new);
                    float p_val = (s_val > -INFINITY) ? native_exp(s_val - m_new) : 0.0f;

                    l_curr[r] = l_curr[r] * alpha + sub_group_reduce_add(p_val);
                    m_curr[r] = m_new;

                    out_acc[r][0] *= alpha;
                    out_acc[r][1] *= alpha;

                    p_weights[r] = p_val;
                } else {
                    p_weights[r] = 0.0f;
                }
            }

            // P · V Accumulation: Load V once per key l, then accumulate across all 8 queries
            #pragma unroll
            for (int l = 0; l < 8; l++) {
                float8 v0 = convert_float8(vload8(0, &v_slm[buf][8 * p + l][lane * 8]));
                float8 v1 = convert_float8(vload8(0, &v_slm[buf][8 * p + l][lane * 8 + 64]));

                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    float pw = sub_group_broadcast(p_weights[r], l);
                    if (pw > 0.0f) {
                        out_acc[r][0] = fma(v0, pw, out_acc[r][0]);
                        out_acc[r][1] = fma(v1, pw, out_acc[r][1]);
                    }
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
        buf = next_buf;
    }

    // Write final output with gate and normalization
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            float inv_l = l_curr[r] > 0.0f ? native_recip(l_curr[r]) : 0.0f;
            float g_val = gate[(size_t)t * ld_gate + h];
            float sc = inv_l * native_recip(1.0f + native_exp(-g_val));

            if (out_f16) {
                __global half *out_h = out_f16 + (size_t)t * ld_out + (size_t)h * D;
                vstore8(convert_half8(out_acc[r][0] * sc), 0, out_h + lane * 8);
                vstore8(convert_half8(out_acc[r][1] * sc), 0, out_h + lane * 8 + 64);
            }
            if (out) {
                __global float *out_f = out + (size_t)t * ld_out + (size_t)h * D;
                vstore8(out_acc[r][0] * sc, 0, out_f + lane * 8);
                vstore8(out_acc[r][1] * sc, 0, out_f + lane * 8 + 64);
            }
        }
    }
}
