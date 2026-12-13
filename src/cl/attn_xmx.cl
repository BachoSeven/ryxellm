/* XMX DPAS FlashAttention kernels. */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_xmx(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D,
    __global uchar *out_q8, int qstride_bytes)
{
    __local uint k_slm[2][8][8][8];
    __local uint v_slm[16][8][8];
    __local uint slm_q[8][8][8][8];

    const int kvh = (int)get_group_id(0);
    const int t_base = (int)get_group_id(1) * 16;
    const int sg_id = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();

    const int grp_head = sg_id & 3;
    const int h = kvh * 4 + grp_head;
    const int tok_half = sg_id >> 2;
    const int tok_base = t_base + tok_half * 8;

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            __global const float *qh = q + (size_t)t * ld_q + (size_t)h * D;
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                int d = u * 16 + lane * 2;
                slm_q[sg_id][u][r][lane] = as_uint(convert_half2((float2)(qh[d + 0], qh[d + 1])));
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                slm_q[sg_id][u][r][lane] = 0u;
            }
        }
    }

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + 15 < n_tok) ? (t_base + 15) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    float m_curr[8];
    float l_curr[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        m_curr[r] = -INFINITY;
        l_curr[r] = 0.0f;
    }
    float8 out_acc[16];
    #pragma unroll
    for (int d_blk = 0; d_blk < 16; d_blk++) {
        out_acc[d_blk] = 0.0f;
    }

    const int ki0 = sg_id * 2, ki1 = ki0 + 1;
    const int k_grp = sg_id >> 2;
    const int k_in0 = (sg_id & 3) * 2;

    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        const int k_idx0 = k_base + ki0, k_idx1 = k_base + ki1;
        const int valid0 = (k_idx0 < k_wg_end);
        const int valid1 = (k_idx1 < k_wg_end);
        const int slot0 = valid0 ? (win > 0 ? (k_idx0 % cap_a) : k_idx0) : 0;
        const int slot1 = valid1 ? (win > 0 ? (k_idx1 % cap_a) : k_idx1) : 0;
        const size_t kv_off0 = ((size_t)slot0 * KV + kvh) * D;
        const size_t kv_off1 = ((size_t)slot1 * KV + kvh) * D;

        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const int elem_off = c * 64 + lane * 8;
            uint4 k0 = (uint4)0, k1 = (uint4)0;
            half8 v0 = (half8)0, v1 = (half8)0;
            if (valid0) {
                k0 = as_uint4(vload8(0, kc + kv_off0 + elem_off));
                v0 = vload8(0, vc + kv_off0 + elem_off);
            }
            if (valid1) {
                k1 = as_uint4(vload8(0, kc + kv_off1 + elem_off));
                v1 = vload8(0, vc + kv_off1 + elem_off);
            }
            const int s_idx = c * 4 + (lane >> 1);
            const int j_base = (lane & 1) * 4;
            vstore2((uint2)(k0.s0, k1.s0), 0, &k_slm[k_grp][s_idx][j_base + 0][k_in0]);
            vstore2((uint2)(k0.s1, k1.s1), 0, &k_slm[k_grp][s_idx][j_base + 1][k_in0]);
            vstore2((uint2)(k0.s2, k1.s2), 0, &k_slm[k_grp][s_idx][j_base + 2][k_in0]);
            vstore2((uint2)(k0.s3, k1.s3), 0, &k_slm[k_grp][s_idx][j_base + 3][k_in0]);

            uint8 pk;
            pk.s0 = as_uint((half2)(v0.s0, v1.s0)); pk.s1 = as_uint((half2)(v0.s1, v1.s1));
            pk.s2 = as_uint((half2)(v0.s2, v1.s2)); pk.s3 = as_uint((half2)(v0.s3, v1.s3));
            pk.s4 = as_uint((half2)(v0.s4, v1.s4)); pk.s5 = as_uint((half2)(v0.s5, v1.s5));
            pk.s6 = as_uint((half2)(v0.s6, v1.s6)); pk.s7 = as_uint((half2)(v0.s7, v1.s7));
            vstore8(pk, 0, &v_slm[c * 8 + lane][sg_id][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = 0.0f;
        float8 acc1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int8 q_s    = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[sg_id][s][0][0]));
            int8 b_val0 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[0][s][0][0]));
            int8 b_val1 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[1][s][0][0]));
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(q_s, b_val0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(q_s, b_val1, acc1);
        }

        int8 p_a;
        const int key_idx0 = k_base + lane;
        const int key_idx1 = k_base + 8 + lane;
        const int src_e = (lane & 3) * 2;

        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int t = tok_base + r;
            int p_tok = pos0 + t;
            int k_start = (win > 0 && p_tok + 1 > win) ? p_tok + 1 - win : 0;
            int k_end   = p_tok + 1;

            float s0 = ((float *)&acc0)[r] * scale;
            float s1 = ((float *)&acc1)[r] * scale;
            if (key_idx0 < k_start || key_idx0 >= k_end || t >= n_tok) s0 = -INFINITY;
            if (key_idx1 < k_start || key_idx1 >= k_end || t >= n_tok) s1 = -INFINITY;

            float row_m = fmax(sub_group_reduce_max(s0), sub_group_reduce_max(s1));
            half hp0 = (half)0.0f, hp1 = (half)0.0f;
            if (row_m > -INFINITY) {
                float m_new = fmax(m_curr[r], row_m);
                float alpha = native_exp(m_curr[r] - m_new);
                float p0 = (s0 > -INFINITY) ? native_exp(s0 - m_new) : 0.0f;
                float p1 = (s1 > -INFINITY) ? native_exp(s1 - m_new) : 0.0f;
                l_curr[r] = l_curr[r] * alpha + sub_group_reduce_add(p0 + p1);
                m_curr[r] = m_new;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    ((float *)&out_acc[d_blk])[r] *= alpha;
                }
                hp0 = (half)p0;
                hp1 = (half)p1;
            }
            uint up0 = (uint)as_ushort(hp0);
            uint up1 = (uint)as_ushort(hp1);
            ushort h_ev = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e)     : intel_sub_group_shuffle(up1, src_e));
            ushort h_od = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e + 1) : intel_sub_group_shuffle(up1, src_e + 1));
            ((uint *)&p_a)[r] = h_ev | (h_od << 16);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 16; d_blk++) {
            int8 b_val = as_int8(intel_sub_group_block_read8((__local const uint *)&v_slm[d_blk][0][0]));
            out_acc[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, b_val, out_acc[d_blk]);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            float inv_l = l_curr[r] > 0.0f ? native_recip(l_curr[r]) : 0.0f;
            float sc_base = (gate && ld_gate == H) ? (inv_l * native_recip(1.0f + native_exp(-gate[(size_t)t * ld_gate + h]))) : inv_l;
            int elem_gate = (gate && ld_gate > H);
            __global const float *gptr = elem_gate ? (gate + (size_t)t * ld_gate + (size_t)h * 2 * D + D) : 0;

            if (out_q8) {
                __global uchar *qb = out_q8 + (size_t)t * qstride_bytes + (size_t)((h * D) >> 5) * 40;
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    float v0 = ((float *)&out_acc[b * 4 + 0])[r] * sc_base;
                    float v1 = ((float *)&out_acc[b * 4 + 1])[r] * sc_base;
                    float v2 = ((float *)&out_acc[b * 4 + 2])[r] * sc_base;
                    float v3 = ((float *)&out_acc[b * 4 + 3])[r] * sc_base;
                    if (elem_gate) {
                        v0 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 0) * 8 + lane]));
                        v1 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 1) * 8 + lane]));
                        v2 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 2) * 8 + lane]));
                        v3 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 3) * 8 + lane]));
                    }
                    store_q8_block_4x8(v0, v1, v2, v3, lane, qb + (size_t)b * 40);
                }
            }
            if (out_f16) {
                __global half *out_h = out_f16 + (size_t)t * ld_out + (size_t)h * D;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_h[d_blk * 8 + lane] = (half)ov;
                }
            }
            if (out) {
                __global float *out_f = out + (size_t)t * ld_out + (size_t)h * D;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_f[d_blk * 8 + lane] = ov;
                }
            }
        }
    }
}

/* Split [n_tok, H, 2, D] (ld_src = 2*H*D) -> compact Q [n_tok, H, D] (ld_dst = H*D). */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_xmx_d256(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D, int heads_per_wg,
    __global uchar *out_q8, int qstride_bytes)
{
    __local uint  k_slm[2][16][8][8];
    __local uint  v_slm[32][8][8];
    __local float s_red[8][2][8][16];

    const int gqa        = H / KV;
    const int head_tiles = gqa / heads_per_wg;
    const int kv_blk     = (int)get_group_id(0);
    const int kvh        = kv_blk / head_tiles;
    const int ht         = kv_blk - kvh * head_tiles;
    const int tok_per_wg = (8 / heads_per_wg) * 8;
    const int t_base     = (int)get_group_id(1) * tok_per_wg;

    const int sg_id    = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int d_half   = sg_id & 1;
    const int pair_id  = sg_id >> 1;
    const int grp_head = pair_id & (heads_per_wg - 1);
    const int tok_blk  = pair_id / heads_per_wg;
    const int h        = kvh * gqa + ht * heads_per_wg + grp_head;
    const int tok_base = t_base + tok_blk * 8;
    const int d_off    = d_half * 128;

    int8 q_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            __global const float *qh = q + (size_t)t * ld_q + (size_t)h * 256 + d_off;
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                int d = s * 16 + lane * 2;
                ((uint *)&q_reg[s])[r] = as_uint(convert_half2((float2)(qh[d], qh[d + 1])));
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; s++) ((uint *)&q_reg[s])[r] = 0u;
        }
    }

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + tok_per_wg - 1 < n_tok) ? (t_base + tok_per_wg - 1) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    float m_curr[8], l_curr[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_curr[r] = -INFINITY; l_curr[r] = 0.0f; }
    float8 out_acc[16];
    #pragma unroll
    for (int d_blk = 0; d_blk < 16; d_blk++) out_acc[d_blk] = 0.0f;

    const int load_sg = sg_id & 7;
    const int c_base  = (sg_id >> 3) * 2;
    const int ki0 = load_sg * 2, ki1 = ki0 + 1;
    const int k_grp = load_sg >> 2;
    const int k_in0 = (load_sg & 3) * 2;
    const int s_base = d_half * 8;
    const int d_slice_base = d_half * 16;

    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        const int k_idx0 = k_base + ki0, k_idx1 = k_base + ki1;
        const int valid0 = (k_idx0 < k_wg_end);
        const int valid1 = (k_idx1 < k_wg_end);
        const int slot0 = valid0 ? (win > 0 ? (k_idx0 % cap_a) : k_idx0) : 0;
        const int slot1 = valid1 ? (win > 0 ? (k_idx1 % cap_a) : k_idx1) : 0;
        const size_t kv_off0 = ((size_t)slot0 * KV + kvh) * 256;
        const size_t kv_off1 = ((size_t)slot1 * KV + kvh) * 256;

        __attribute__((opencl_unroll_hint(1)))
        for (int lc = 0; lc < 2; lc++) {
            const int c = c_base + lc;
            const int elem_off = c * 64 + lane * 8;
            uint4 k0 = (uint4)0, k1 = (uint4)0;
            half8 v0 = (half8)0, v1 = (half8)0;
            if (valid0) {
                k0 = as_uint4(vload8(0, kc + kv_off0 + elem_off));
                v0 = vload8(0, vc + kv_off0 + elem_off);
            }
            if (valid1) {
                k1 = as_uint4(vload8(0, kc + kv_off1 + elem_off));
                v1 = vload8(0, vc + kv_off1 + elem_off);
            }
            const int s_idx = c * 4 + (lane >> 1);
            const int j_base = (lane & 1) * 4;
            vstore2((uint2)(k0.s0, k1.s0), 0, &k_slm[k_grp][s_idx][j_base + 0][k_in0]);
            vstore2((uint2)(k0.s1, k1.s1), 0, &k_slm[k_grp][s_idx][j_base + 1][k_in0]);
            vstore2((uint2)(k0.s2, k1.s2), 0, &k_slm[k_grp][s_idx][j_base + 2][k_in0]);
            vstore2((uint2)(k0.s3, k1.s3), 0, &k_slm[k_grp][s_idx][j_base + 3][k_in0]);

            uint8 pk;
            pk.s0 = as_uint((half2)(v0.s0, v1.s0)); pk.s1 = as_uint((half2)(v0.s1, v1.s1));
            pk.s2 = as_uint((half2)(v0.s2, v1.s2)); pk.s3 = as_uint((half2)(v0.s3, v1.s3));
            pk.s4 = as_uint((half2)(v0.s4, v1.s4)); pk.s5 = as_uint((half2)(v0.s5, v1.s5));
            pk.s6 = as_uint((half2)(v0.s6, v1.s6)); pk.s7 = as_uint((half2)(v0.s7, v1.s7));
            vstore8(pk, 0, &v_slm[c * 8 + lane][load_sg][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int8 b_val0 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[0][s_base + s][0][0]));
            int8 b_val1 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[1][s_base + s][0][0]));
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[s], b_val0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[s], b_val1, acc1);
        }
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            s_red[pair_id][d_half][r][lane]     = ((float *)&acc0)[r];
            s_red[pair_id][d_half][r][8 + lane] = ((float *)&acc1)[r];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int8 p_a;
        const int key_idx0 = k_base + lane;
        const int key_idx1 = k_base + 8 + lane;
        const int src_e = (lane & 3) * 2;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int t = tok_base + r;
            int p_tok = pos0 + t;
            int k_start = (win > 0 && p_tok + 1 > win) ? p_tok + 1 - win : 0;
            int k_end   = p_tok + 1;
            float s0 = (s_red[pair_id][0][r][lane]     + s_red[pair_id][1][r][lane])     * scale;
            float s1 = (s_red[pair_id][0][r][8 + lane] + s_red[pair_id][1][r][8 + lane]) * scale;
            if (key_idx0 < k_start || key_idx0 >= k_end || t >= n_tok) s0 = -INFINITY;
            if (key_idx1 < k_start || key_idx1 >= k_end || t >= n_tok) s1 = -INFINITY;
            float row_m = fmax(sub_group_reduce_max(s0), sub_group_reduce_max(s1));
            half hp0 = (half)0.0f, hp1 = (half)0.0f;
            if (row_m > -INFINITY) {
                float m_new = fmax(m_curr[r], row_m);
                float alpha = native_exp(m_curr[r] - m_new);
                float p0 = (s0 > -INFINITY) ? native_exp(s0 - m_new) : 0.0f;
                float p1 = (s1 > -INFINITY) ? native_exp(s1 - m_new) : 0.0f;
                l_curr[r] = l_curr[r] * alpha + sub_group_reduce_add(p0 + p1);
                m_curr[r] = m_new;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) ((float *)&out_acc[d_blk])[r] *= alpha;
                hp0 = (half)p0; hp1 = (half)p1;
            }
            uint up0 = (uint)as_ushort(hp0), up1 = (uint)as_ushort(hp1);
            ushort h_ev = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e)     : intel_sub_group_shuffle(up1, src_e));
            ushort h_od = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e + 1) : intel_sub_group_shuffle(up1, src_e + 1));
            ((uint *)&p_a)[r] = h_ev | (h_od << 16);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 16; d_blk++) {
            int8 b_val = as_int8(intel_sub_group_block_read8((__local const uint *)&v_slm[d_slice_base + d_blk][0][0]));
            out_acc[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, b_val, out_acc[d_blk]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            float inv_l = l_curr[r] > 0.0f ? native_recip(l_curr[r]) : 0.0f;
            float sc_base = (gate && ld_gate == H) ? (inv_l * native_recip(1.0f + native_exp(-gate[(size_t)t * ld_gate + h]))) : inv_l;
            int elem_gate = (gate && ld_gate > H);
            __global const float *gptr = elem_gate ? (gate + (size_t)t * ld_gate + (size_t)h * 512 + 256 + d_off) : 0;
            if (out_q8) {
                __global uchar *qb = out_q8 + (size_t)t * qstride_bytes + (size_t)((h * 256 + d_off) >> 5) * 40;
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    float v0 = ((float *)&out_acc[b * 4 + 0])[r] * sc_base;
                    float v1 = ((float *)&out_acc[b * 4 + 1])[r] * sc_base;
                    float v2 = ((float *)&out_acc[b * 4 + 2])[r] * sc_base;
                    float v3 = ((float *)&out_acc[b * 4 + 3])[r] * sc_base;
                    if (elem_gate) {
                        v0 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 0) * 8 + lane]));
                        v1 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 1) * 8 + lane]));
                        v2 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 2) * 8 + lane]));
                        v3 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 3) * 8 + lane]));
                    }
                    store_q8_block_4x8(v0, v1, v2, v3, lane, qb + (size_t)b * 40);
                }
            }
            if (out_f16) {
                __global half *out_h = out_f16 + (size_t)t * ld_out + (size_t)h * 256 + d_off;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_h[d_blk * 8 + lane] = (half)ov;
                }
            }
            if (out) {
                __global float *out_f = out + (size_t)t * ld_out + (size_t)h * 256 + d_off;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_f[d_blk * 8 + lane] = ov;
                }
            }
        }
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_xmx_d512(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D, int heads_per_wg,
    __global uchar *out_q8, int qstride_bytes)
{
    __local uint  k_slm[2][32][8][8];
    __local uint  v_slm[64][8][8];
    __local float s_red[4][4][8][16];

    const int gqa        = H / KV;
    const int head_tiles = gqa / heads_per_wg;
    const int kv_blk     = (int)get_group_id(0);
    const int kvh        = kv_blk / head_tiles;
    const int ht         = kv_blk - kvh * head_tiles;
    const int tok_per_wg = (4 / heads_per_wg) * 8;
    const int t_base     = (int)get_group_id(1) * tok_per_wg;

    const int sg_id    = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int d_q      = sg_id & 3;
    const int pair_id  = sg_id >> 2;
    const int grp_head = pair_id & (heads_per_wg - 1);
    const int tok_blk  = pair_id / heads_per_wg;
    const int h        = kvh * gqa + ht * heads_per_wg + grp_head;
    const int tok_base = t_base + tok_blk * 8;
    const int d_off    = d_q * 128;

    int8 q_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            __global const float *qh = q + (size_t)t * ld_q + (size_t)h * 512 + d_off;
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                int d = s * 16 + lane * 2;
                ((uint *)&q_reg[s])[r] = as_uint(convert_half2((float2)(qh[d], qh[d + 1])));
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; s++) ((uint *)&q_reg[s])[r] = 0u;
        }
    }

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + tok_per_wg - 1 < n_tok) ? (t_base + tok_per_wg - 1) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    float m_curr[8], l_curr[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_curr[r] = -INFINITY; l_curr[r] = 0.0f; }
    float8 out_acc[16];
    #pragma unroll
    for (int d_blk = 0; d_blk < 16; d_blk++) out_acc[d_blk] = 0.0f;

    const int load_sg = sg_id & 7;
    const int c_base  = (sg_id >> 3) * 4;
    const int ki0 = load_sg * 2, ki1 = ki0 + 1;
    const int k_grp = load_sg >> 2;
    const int k_in0 = (load_sg & 3) * 2;
    const int s_base = d_q * 8;
    const int d_slice_base = d_q * 16;

    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        const int k_idx0 = k_base + ki0, k_idx1 = k_base + ki1;
        const int valid0 = (k_idx0 < k_wg_end);
        const int valid1 = (k_idx1 < k_wg_end);
        const int slot0 = valid0 ? (win > 0 ? (k_idx0 % cap_a) : k_idx0) : 0;
        const int slot1 = valid1 ? (win > 0 ? (k_idx1 % cap_a) : k_idx1) : 0;
        const size_t kv_off0 = ((size_t)slot0 * KV + kvh) * 512;
        const size_t kv_off1 = ((size_t)slot1 * KV + kvh) * 512;

        __attribute__((opencl_unroll_hint(1)))
        for (int lc = 0; lc < 4; lc++) {
            const int c = c_base + lc;
            const int elem_off = c * 64 + lane * 8;
            uint4 k0 = (uint4)0, k1 = (uint4)0;
            half8 v0 = (half8)0, v1 = (half8)0;
            if (valid0) {
                k0 = as_uint4(vload8(0, kc + kv_off0 + elem_off));
                v0 = vload8(0, vc + kv_off0 + elem_off);
            }
            if (valid1) {
                k1 = as_uint4(vload8(0, kc + kv_off1 + elem_off));
                v1 = vload8(0, vc + kv_off1 + elem_off);
            }
            const int s_idx = c * 4 + (lane >> 1);
            const int j_base = (lane & 1) * 4;
            vstore2((uint2)(k0.s0, k1.s0), 0, &k_slm[k_grp][s_idx][j_base + 0][k_in0]);
            vstore2((uint2)(k0.s1, k1.s1), 0, &k_slm[k_grp][s_idx][j_base + 1][k_in0]);
            vstore2((uint2)(k0.s2, k1.s2), 0, &k_slm[k_grp][s_idx][j_base + 2][k_in0]);
            vstore2((uint2)(k0.s3, k1.s3), 0, &k_slm[k_grp][s_idx][j_base + 3][k_in0]);

            uint8 pk;
            pk.s0 = as_uint((half2)(v0.s0, v1.s0)); pk.s1 = as_uint((half2)(v0.s1, v1.s1));
            pk.s2 = as_uint((half2)(v0.s2, v1.s2)); pk.s3 = as_uint((half2)(v0.s3, v1.s3));
            pk.s4 = as_uint((half2)(v0.s4, v1.s4)); pk.s5 = as_uint((half2)(v0.s5, v1.s5));
            pk.s6 = as_uint((half2)(v0.s6, v1.s6)); pk.s7 = as_uint((half2)(v0.s7, v1.s7));
            vstore8(pk, 0, &v_slm[c * 8 + lane][load_sg][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int8 b_val0 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[0][s_base + s][0][0]));
            int8 b_val1 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[1][s_base + s][0][0]));
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[s], b_val0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[s], b_val1, acc1);
        }
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            s_red[pair_id][d_q][r][lane]     = ((float *)&acc0)[r];
            s_red[pair_id][d_q][r][8 + lane] = ((float *)&acc1)[r];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int8 p_a;
        const int key_idx0 = k_base + lane;
        const int key_idx1 = k_base + 8 + lane;
        const int src_e = (lane & 3) * 2;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int t = tok_base + r;
            int p_tok = pos0 + t;
            int k_start = (win > 0 && p_tok + 1 > win) ? p_tok + 1 - win : 0;
            int k_end   = p_tok + 1;
            float s0 = ((s_red[pair_id][0][r][lane]     + s_red[pair_id][1][r][lane]) +
                        (s_red[pair_id][2][r][lane]     + s_red[pair_id][3][r][lane]))     * scale;
            float s1 = ((s_red[pair_id][0][r][8 + lane] + s_red[pair_id][1][r][8 + lane]) +
                        (s_red[pair_id][2][r][8 + lane] + s_red[pair_id][3][r][8 + lane])) * scale;
            if (key_idx0 < k_start || key_idx0 >= k_end || t >= n_tok) s0 = -INFINITY;
            if (key_idx1 < k_start || key_idx1 >= k_end || t >= n_tok) s1 = -INFINITY;
            float row_m = fmax(sub_group_reduce_max(s0), sub_group_reduce_max(s1));
            half hp0 = (half)0.0f, hp1 = (half)0.0f;
            if (row_m > -INFINITY) {
                float m_new = fmax(m_curr[r], row_m);
                float alpha = native_exp(m_curr[r] - m_new);
                float p0 = (s0 > -INFINITY) ? native_exp(s0 - m_new) : 0.0f;
                float p1 = (s1 > -INFINITY) ? native_exp(s1 - m_new) : 0.0f;
                l_curr[r] = l_curr[r] * alpha + sub_group_reduce_add(p0 + p1);
                m_curr[r] = m_new;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) ((float *)&out_acc[d_blk])[r] *= alpha;
                hp0 = (half)p0; hp1 = (half)p1;
            }
            uint up0 = (uint)as_ushort(hp0), up1 = (uint)as_ushort(hp1);
            ushort h_ev = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e)     : intel_sub_group_shuffle(up1, src_e));
            ushort h_od = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e + 1) : intel_sub_group_shuffle(up1, src_e + 1));
            ((uint *)&p_a)[r] = h_ev | (h_od << 16);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 16; d_blk++) {
            int8 b_val = as_int8(intel_sub_group_block_read8((__local const uint *)&v_slm[d_slice_base + d_blk][0][0]));
            out_acc[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, b_val, out_acc[d_blk]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            float inv_l = l_curr[r] > 0.0f ? native_recip(l_curr[r]) : 0.0f;
            float sc_base = (gate && ld_gate == H) ? (inv_l * native_recip(1.0f + native_exp(-gate[(size_t)t * ld_gate + h]))) : inv_l;
            int elem_gate = (gate && ld_gate > H);
            __global const float *gptr = elem_gate ? (gate + (size_t)t * ld_gate + (size_t)h * 1024 + 512 + d_off) : 0;
            if (out_q8) {
                __global uchar *qb = out_q8 + (size_t)t * qstride_bytes + (size_t)((h * 512 + d_off) >> 5) * 40;
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    float v0 = ((float *)&out_acc[b * 4 + 0])[r] * sc_base;
                    float v1 = ((float *)&out_acc[b * 4 + 1])[r] * sc_base;
                    float v2 = ((float *)&out_acc[b * 4 + 2])[r] * sc_base;
                    float v3 = ((float *)&out_acc[b * 4 + 3])[r] * sc_base;
                    if (elem_gate) {
                        v0 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 0) * 8 + lane]));
                        v1 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 1) * 8 + lane]));
                        v2 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 2) * 8 + lane]));
                        v3 *= native_recip(1.0f + native_exp(-gptr[(b * 4 + 3) * 8 + lane]));
                    }
                    store_q8_block_4x8(v0, v1, v2, v3, lane, qb + (size_t)b * 40);
                }
            }
            if (out_f16) {
                __global half *out_h = out_f16 + (size_t)t * ld_out + (size_t)h * 512 + d_off;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_h[d_blk * 8 + lane] = (half)ov;
                }
            }
            if (out) {
                __global float *out_f = out + (size_t)t * ld_out + (size_t)h * 512 + d_off;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_f[d_blk * 8 + lane] = ov;
                }
            }
        }
    }
}

/* =========================================================================
 * On-the-fly dequantized Quantized-Weight x FP16-Activation XMX DPAS kernels
 *
 * Reads the existing repacked Q4_0 / Q4_1 / Q5_K / Q8_0 weight slabs (0 bytes
 * of fp16_b_buf weight bloat), unpacks 32 integer weights to exact FP16 in
 * registers once per 32-element block, and multiplies against FP16 activations
 * staged in 16 KiB SLM using intel_sub_group_f16_f16_matrix_mad_k16.
 * ========================================================================= */


__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_rel_xmx_d128(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *table_tmp, int n_ext,
    __global const float *sinks,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D)
{
    __local uint k_slm[2][8][8][8];
    __local uint v_slm[16][8][8];
    __local uint slm_q[8][8][8][8];

    const int grp = H / KV;
    const int grp_chunks = (grp + 3) >> 2;
    const int gid0 = (int)get_group_id(0);
    const int kvh = gid0 / grp_chunks;
    const int grp_base = (gid0 % grp_chunks) * 4;
    const int t_base = (int)get_group_id(1) * 16;
    const int sg_id = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();

    const int grp_head = sg_id & 3;
    const int h = kvh * grp + grp_base + grp_head;
    const int valid_h = (grp_base + grp_head < grp) && (h < H);
    const int tok_half = sg_id >> 2;
    const int tok_base = t_base + tok_half * 8;

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && valid_h) {
            __global const float *qh = q + (size_t)t * ld_q + (size_t)h * D;
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                int d = u * 16 + lane * 2;
                slm_q[sg_id][u][r][lane] = as_uint(convert_half2((float2)(qh[d + 0], qh[d + 1])));
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                slm_q[sg_id][u][r][lane] = 0u;
            }
        }
    }

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + 15 < n_tok) ? (t_base + 15) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    float m_curr[8];
    float l_curr[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        m_curr[r] = 0.0f;
        l_curr[r] = 1.0f;
    }
    float8 out_acc[16];
    #pragma unroll
    for (int d_blk = 0; d_blk < 16; d_blk++) {
        out_acc[d_blk] = 0.0f;
    }

    const int ki0 = sg_id * 2, ki1 = ki0 + 1;
    const int k_grp = sg_id >> 2;
    const int k_in0 = (sg_id & 3) * 2;

    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        const int k_idx0 = k_base + ki0, k_idx1 = k_base + ki1;
        const int valid0 = (k_idx0 < k_wg_end);
        const int valid1 = (k_idx1 < k_wg_end);
        const int slot0 = valid0 ? (win > 0 ? (k_idx0 % cap_a) : k_idx0) : 0;
        const int slot1 = valid1 ? (win > 0 ? (k_idx1 % cap_a) : k_idx1) : 0;
        const size_t kv_off0 = ((size_t)slot0 * KV + kvh) * D;
        const size_t kv_off1 = ((size_t)slot1 * KV + kvh) * D;

        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const int elem_off = c * 64 + lane * 8;
            uint4 k0 = (uint4)0, k1 = (uint4)0;
            half8 v0 = (half8)0, v1 = (half8)0;
            if (valid0) {
                k0 = as_uint4(vload8(0, kc + kv_off0 + elem_off));
                v0 = vload8(0, vc + kv_off0 + elem_off);
            }
            if (valid1) {
                k1 = as_uint4(vload8(0, kc + kv_off1 + elem_off));
                v1 = vload8(0, vc + kv_off1 + elem_off);
            }
            const int s_idx = c * 4 + (lane >> 1);
            const int j_base = (lane & 1) * 4;
            vstore2((uint2)(k0.s0, k1.s0), 0, &k_slm[k_grp][s_idx][j_base + 0][k_in0]);
            vstore2((uint2)(k0.s1, k1.s1), 0, &k_slm[k_grp][s_idx][j_base + 1][k_in0]);
            vstore2((uint2)(k0.s2, k1.s2), 0, &k_slm[k_grp][s_idx][j_base + 2][k_in0]);
            vstore2((uint2)(k0.s3, k1.s3), 0, &k_slm[k_grp][s_idx][j_base + 3][k_in0]);

            uint8 pk;
            pk.s0 = as_uint((half2)(v0.s0, v1.s0)); pk.s1 = as_uint((half2)(v0.s1, v1.s1));
            pk.s2 = as_uint((half2)(v0.s2, v1.s2)); pk.s3 = as_uint((half2)(v0.s3, v1.s3));
            pk.s4 = as_uint((half2)(v0.s4, v1.s4)); pk.s5 = as_uint((half2)(v0.s5, v1.s5));
            pk.s6 = as_uint((half2)(v0.s6, v1.s6)); pk.s7 = as_uint((half2)(v0.s7, v1.s7));
            vstore8(pk, 0, &v_slm[c * 8 + lane][sg_id][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = 0.0f;
        float8 acc1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int8 q_s    = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[sg_id][s][0][0]));
            int8 b_val0 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[0][s][0][0]));
            int8 b_val1 = as_int8(intel_sub_group_block_read8((__local const uint *)&k_slm[1][s][0][0]));
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(q_s, b_val0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(q_s, b_val1, acc1);
        }

        int8 p_a;
        const int key_idx0 = k_base + lane;
        const int key_idx1 = k_base + 8 + lane;
        const int src_e = (lane & 3) * 2;

        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int t = tok_base + r;
            int p_tok = pos0 + t;
            int k_start = (win > 0 && p_tok + 1 > win) ? p_tok + 1 - win : 0;
            int k_end   = p_tok + 1;

            float s0 = ((float *)&acc0)[r] * scale;
            float s1 = ((float *)&acc1)[r] * scale;
            if (key_idx0 < k_start || key_idx0 >= k_end || t >= n_tok || !valid_h) {
                s0 = -INFINITY;
            } else {
                int dist0 = p_tok - key_idx0;
                s0 += (dist0 >= 0 && dist0 < n_ext)
                    ? table_tmp[((size_t)t * H + h) * n_ext + dist0]
                    : -sinks[(size_t)t * H + h];
            }
            if (key_idx1 < k_start || key_idx1 >= k_end || t >= n_tok || !valid_h) {
                s1 = -INFINITY;
            } else {
                int dist1 = p_tok - key_idx1;
                s1 += (dist1 >= 0 && dist1 < n_ext)
                    ? table_tmp[((size_t)t * H + h) * n_ext + dist1]
                    : -sinks[(size_t)t * H + h];
            }

            float row_m = fmax(sub_group_reduce_max(s0), sub_group_reduce_max(s1));
            half hp0 = (half)0.0f, hp1 = (half)0.0f;
            if (row_m > -INFINITY) {
                float m_new = fmax(m_curr[r], row_m);
                float alpha = exp(m_curr[r] - m_new);
                float p0 = (s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
                float p1 = (s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
                l_curr[r] = l_curr[r] * alpha + sub_group_reduce_add(p0 + p1);
                m_curr[r] = m_new;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    ((float *)&out_acc[d_blk])[r] *= alpha;
                }
                hp0 = (half)p0;
                hp1 = (half)p1;
            }
            uint up0 = (uint)as_ushort(hp0);
            uint up1 = (uint)as_ushort(hp1);
            ushort h_ev = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e)     : intel_sub_group_shuffle(up1, src_e));
            ushort h_od = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e + 1) : intel_sub_group_shuffle(up1, src_e + 1));
            ((uint *)&p_a)[r] = h_ev | (h_od << 16);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 16; d_blk++) {
            int8 b_val = as_int8(intel_sub_group_block_read8((__local const uint *)&v_slm[d_blk][0][0]));
            out_acc[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, b_val, out_acc[d_blk]);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && valid_h) {
            float inv_l = native_recip(l_curr[r]);
            __global const float *gptr = gate + (size_t)t * ld_gate + (size_t)h * D;
            if (out_f16) {
                __global half *out_h = out_f16 + (size_t)t * ld_out + (size_t)h * D;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * inv_l;
                    ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_h[d_blk * 8 + lane] = (half)ov;
                }
            }
            if (out) {
                __global float *out_f = out + (size_t)t * ld_out + (size_t)h * D;
                #pragma unroll
                for (int d_blk = 0; d_blk < 16; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * inv_l;
                    ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_f[d_blk * 8 + lane] = ov;
                }
            }
        }
    }
}

/* SiTU activation on [n_pairs, 2*FF] float -> [n_pairs, FF] half. local_size = 64, groupCountX = (FF+63)/64, groupCountY = n_pairs. */

