/* XMX vision encoder kernels. */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_attn_bidir_xmx_f16(
    __global const float * restrict q,
    __global const float * restrict k,
    __global const float * restrict v,
    __global half * restrict out_f16,
    int np, int H, int KV, int D, float scale)
{
    __local uint k_slm[2][8][8][8];
    __local uint v_slm[16][8][8];
    __local uint slm_q[8][8][8][8];

    const int sg_id = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int t_base   = (int)get_group_id(0) * 64;
    const int tok_base = t_base + sg_id * 8;
    const int h        = (int)get_group_id(1);
    const int kvh      = h / (H / KV);
    const int n_s      = D >> 4;
    const int n_dblk   = D >> 3;

    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < np) {
            __global const float *qh = q + ((size_t)t * H + h) * D;
            for (int u = 0; u < n_s; u++) {
                int d = u * 16 + lane * 2;
                slm_q[sg_id][u][r][lane] = as_uint(convert_half2((float2)(qh[d], qh[d + 1])));
            }
        } else {
            for (int u = 0; u < n_s; u++)
                slm_q[sg_id][u][r][lane] = 0u;
        }
    }

    float m_curr[8], l_curr[8];
    for (int r = 0; r < 8; r++) { m_curr[r] = -INFINITY; l_curr[r] = 0.0f; }
    float8 out_acc[16];
    for (int d_blk = 0; d_blk < n_dblk; d_blk++) out_acc[d_blk] = 0.0f;

    const int k_idx0_off = sg_id * 2;
    const int k_idx1_off = k_idx0_off + 1;
    const int k_grp      = sg_id >> 2;
    const int k_in0      = (sg_id & 3) * 2;
    const int src_e      = (lane & 3) * 2;
    const size_t kv_stride = (size_t)KV * D;
    const size_t kv_hoff   = (size_t)kvh * D;

    for (int k_base = 0; k_base < np; k_base += 16) {
        const int k_idx0 = k_base + k_idx0_off;
        const int k_idx1 = k_base + k_idx1_off;
        const int valid0 = (k_idx0 < np);
        const int valid1 = (k_idx1 < np);
        __global const float *kp0 = k + (size_t)k_idx0 * kv_stride + kv_hoff;
        __global const float *kp1 = k + (size_t)k_idx1 * kv_stride + kv_hoff;
        __global const float *vp0 = v + (size_t)k_idx0 * kv_stride + kv_hoff;
        __global const float *vp1 = v + (size_t)k_idx1 * kv_stride + kv_hoff;

        for (int s = 0; s < n_s; s++) {
            int d = s * 16 + lane * 2;
            k_slm[k_grp][s][lane][k_in0 + 0] = valid0 ? as_uint(convert_half2((float2)(kp0[d], kp0[d + 1]))) : 0u;
            k_slm[k_grp][s][lane][k_in0 + 1] = valid1 ? as_uint(convert_half2((float2)(kp1[d], kp1[d + 1]))) : 0u;
        }
        for (int d_blk = 0; d_blk < n_dblk; d_blk++) {
            int d = d_blk * 8 + lane;
            half hv0 = valid0 ? convert_half(vp0[d]) : (half)0.0f;
            half hv1 = valid1 ? convert_half(vp1[d]) : (half)0.0f;
            v_slm[d_blk][sg_id][lane] = as_uint((half2)(hv0, hv1));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = 0.0f;
        float8 acc1 = 0.0f;
        for (int s = 0; s < n_s; s++) {
            int8 q_s    = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[sg_id][s][0][0]));
            int8 b_val0 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[0][s][0][0]));
            int8 b_val1 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[1][s][0][0]));
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(q_s, b_val0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(q_s, b_val1, acc1);
        }

        int8 p_a;
        const int key_idx0 = k_base + lane;
        const int key_idx1 = k_base + 8 + lane;

        for (int r = 0; r < 8; r++) {
            float s0 = (key_idx0 < np) ? (((float *)&acc0)[r] * scale) : -INFINITY;
            float s1 = (key_idx1 < np) ? (((float *)&acc1)[r] * scale) : -INFINITY;
            float row_m = fmax(sub_group_reduce_max(s0), sub_group_reduce_max(s1));
            float m_new = fmax(m_curr[r], row_m);
            float alpha = native_exp(m_curr[r] - m_new);
            float p0 = (s0 > -INFINITY) ? native_exp(s0 - m_new) : 0.0f;
            float p1 = (s1 > -INFINITY) ? native_exp(s1 - m_new) : 0.0f;
            l_curr[r] = l_curr[r] * alpha + sub_group_reduce_add(p0 + p1);
            m_curr[r] = m_new;
            for (int d_blk = 0; d_blk < n_dblk; d_blk++) {
                ((float *)&out_acc[d_blk])[r] *= alpha;
            }
            uint up0 = (uint)as_ushort((half)p0);
            uint up1 = (uint)as_ushort((half)p1);
            uint s0_ev = intel_sub_group_shuffle(up0, src_e);
            uint s1_ev = intel_sub_group_shuffle(up1, src_e);
            uint s0_od = intel_sub_group_shuffle(up0, src_e + 1);
            uint s1_od = intel_sub_group_shuffle(up1, src_e + 1);
            ushort h_ev = (ushort)((lane < 4) ? s0_ev : s1_ev);
            ushort h_od = (ushort)((lane < 4) ? s0_od : s1_od);
            ((uint *)&p_a)[r] = h_ev | (h_od << 16);
        }

        for (int d_blk = 0; d_blk < n_dblk; d_blk++) {
            int8 b_val = as_int8(intel_sub_group_block_read8((__local const uint *)&v_slm[d_blk][0][0]));
            out_acc[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, b_val, out_acc[d_blk]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < np) {
            float inv_l = l_curr[r] > 0.0f ? native_recip(l_curr[r]) : 0.0f;
            __global half *op = out_f16 + ((size_t)t * H + h) * D;
            for (int d_blk = 0; d_blk < n_dblk; d_blk++) {
                op[d_blk * 8 + lane] = convert_half(((float *)&out_acc[d_blk])[r] * inv_l);
            }
        }
    }
}


