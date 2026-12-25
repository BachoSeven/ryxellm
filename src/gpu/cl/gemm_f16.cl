/* XMX FP16 systolic GEMM and fused gate+up+silu kernels. */

/* =========================================================================
 * Hardware Systolic FP16 DPAS GEMM & Activation Kernels
 * ========================================================================= */

#define SELECT_TASK_F16(wg) \
    __global const uint *b_ptr = b_ptr0; \
    __global float      *y     = y0;     \
    int out_rows = out_rows4.s0, ldy = ldy4.s0, local_wg = (wg); \
    if ((wg) >= wg_end.s0) { \
        if ((wg) < wg_end.s1) { \
            b_ptr = b_ptr1; y = y1; \
            out_rows = out_rows4.s1; ldy = ldy4.s1; local_wg = (wg) - wg_end.s0; \
        } else if ((wg) < wg_end.s2) { \
            b_ptr = b_ptr2; y = y2; \
            out_rows = out_rows4.s2; ldy = ldy4.s2; local_wg = (wg) - wg_end.s1; \
        } else { \
            b_ptr = b_ptr3; y = y3; \
            out_rows = out_rows4.s3; ldy = ldy4.s3; local_wg = (wg) - wg_end.s2; \
        } \
    }

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_f16_systolic_64x128(
    __global const uint *b_ptr0, __global float *y0,
    __global const uint *b_ptr1, __global float *y1,
    __global const uint *b_ptr2, __global float *y2,
    __global const uint *b_ptr3, __global float *y3,
    __global const half * restrict A, int ld_a,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int K, int n_tok)
{
    __local uint slm_a[2][64][32];

    SELECT_TASK_F16((int)get_group_id(1));

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    const int m_half = sg_id >> 2;              /* 0 for sg 0..3; 1 for sg 4..7 */
    const int sg_in_half = sg_id & 3;           /* 0..3 */

    const int wg_m = (int)get_group_id(0) * 64; /* token offset along X */
    const int wg_n = local_wg * 128;            /* column offset within selected task along Y */

    const int col_grp0 = (wg_n + sg_in_half * 32) / 8;
    const int b32 = col_grp0 >> 2;
    const size_t b_block_stride = (size_t)(K >> 4) * 256;
    __global const uint *b_block = b_ptr + (size_t)b32 * b_block_stride;

    float8 c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float8 c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float8 c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float8 c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    const int k_tiles = K >> 6;
    const int k_rem = (K & 63) >> 4; /* 0..3 trailing 16-half blocks */
    const int tok_row = lid;
    const int m_idx = wg_m + tok_row;
    const int tok_base = m_half * 32;

    if (k_tiles > 0) {
        if (m_idx < n_tok) {
            __global const uint *src_u = (__global const uint *)(A + (size_t)m_idx * ld_a + 0);
            vstore8(vload8(0, src_u + 0),  0, &slm_a[0][tok_row][0]);
            vstore8(vload8(0, src_u + 8),  0, &slm_a[0][tok_row][8]);
            vstore8(vload8(0, src_u + 16), 0, &slm_a[0][tok_row][16]);
            vstore8(vload8(0, src_u + 24), 0, &slm_a[0][tok_row][24]);
        } else {
            uint8 zero = 0u;
            vstore8(zero, 0, &slm_a[0][tok_row][0]);
            vstore8(zero, 0, &slm_a[0][tok_row][8]);
            vstore8(zero, 0, &slm_a[0][tok_row][16]);
            vstore8(zero, 0, &slm_a[0][tok_row][24]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int kt = 0; kt < k_tiles; kt++) {
        const int buf_cur  = kt & 1;
        const int buf_next = 1 - buf_cur;

        if (kt + 1 < k_tiles) {
            if (m_idx < n_tok) {
                __global const uint *src_u = (__global const uint *)(A + (size_t)m_idx * ld_a + ((kt + 1) * 64));
                vstore8(vload8(0, src_u + 0),  0, &slm_a[buf_next][tok_row][0]);
                vstore8(vload8(0, src_u + 8),  0, &slm_a[buf_next][tok_row][8]);
                vstore8(vload8(0, src_u + 16), 0, &slm_a[buf_next][tok_row][16]);
                vstore8(vload8(0, src_u + 24), 0, &slm_a[buf_next][tok_row][24]);
            } else {
                uint8 zero = 0u;
                vstore8(zero, 0, &slm_a[buf_next][tok_row][0]);
                vstore8(zero, 0, &slm_a[buf_next][tok_row][8]);
                vstore8(zero, 0, &slm_a[buf_next][tok_row][16]);
                vstore8(zero, 0, &slm_a[buf_next][tok_row][24]);
            }
        }

        #pragma unroll
        for (int step = 0; step < 4; step++) {
            const int kb = (kt * 4) + step;
            const int k_off = step * 8 + lane;
            __global const uint *cur_bp = b_block + (size_t)kb * 256;

            int8 a0, a1, a2, a3;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                ((uint *)&a0)[r] = slm_a[buf_cur][tok_base + 0  + r][k_off];
                ((uint *)&a1)[r] = slm_a[buf_cur][tok_base + 8  + r][k_off];
                ((uint *)&a2)[r] = slm_a[buf_cur][tok_base + 16 + r][k_off];
                ((uint *)&a3)[r] = slm_a[buf_cur][tok_base + 24 + r][k_off];
            }

            {
                int8 cur_b0 = as_int8(intel_sub_group_block_read8(cur_bp + 0));
                c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b0, c00);
                c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b0, c10);
                c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b0, c20);
                c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b0, c30);
            }
            {
                int8 cur_b1 = as_int8(intel_sub_group_block_read8(cur_bp + 64));
                c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b1, c01);
                c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b1, c11);
                c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b1, c21);
                c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b1, c31);
            }
            {
                int8 cur_b2 = as_int8(intel_sub_group_block_read8(cur_bp + 128));
                c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b2, c02);
                c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b2, c12);
                c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b2, c22);
                c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b2, c32);
            }
            {
                int8 cur_b3 = as_int8(intel_sub_group_block_read8(cur_bp + 192));
                c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b3, c03);
                c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b3, c13);
                c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b3, c23);
                c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b3, c33);
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (k_rem > 0) {
        if (m_idx < n_tok) {
            __global const uint *src_u = (__global const uint *)(A + (size_t)m_idx * ld_a + (k_tiles * 64));
            for (int step = 0; step < k_rem; step++)
                vstore8(vload8(0, src_u + step * 8), 0, &slm_a[0][tok_row][step * 8]);
        } else {
            uint8 zero = 0u;
            for (int step = 0; step < k_rem; step++)
                vstore8(zero, 0, &slm_a[0][tok_row][step * 8]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = 0; step < k_rem; step++) {
            const int kb = (k_tiles * 4) + step;
            const int k_off = step * 8 + lane;
            __global const uint *cur_bp = b_block + (size_t)kb * 256;

            int8 a0, a1, a2, a3;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                ((uint *)&a0)[r] = slm_a[0][tok_base + 0  + r][k_off];
                ((uint *)&a1)[r] = slm_a[0][tok_base + 8  + r][k_off];
                ((uint *)&a2)[r] = slm_a[0][tok_base + 16 + r][k_off];
                ((uint *)&a3)[r] = slm_a[0][tok_base + 24 + r][k_off];
            }

            {
                int8 cur_b0 = as_int8(intel_sub_group_block_read8(cur_bp + 0));
                c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b0, c00);
                c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b0, c10);
                c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b0, c20);
                c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b0, c30);
            }
            {
                int8 cur_b1 = as_int8(intel_sub_group_block_read8(cur_bp + 64));
                c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b1, c01);
                c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b1, c11);
                c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b1, c21);
                c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b1, c31);
            }
            {
                int8 cur_b2 = as_int8(intel_sub_group_block_read8(cur_bp + 128));
                c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b2, c02);
                c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b2, c12);
                c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b2, c22);
                c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b2, c32);
            }
            {
                int8 cur_b3 = as_int8(intel_sub_group_block_read8(cur_bp + 192));
                c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b3, c03);
                c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b3, c13);
                c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b3, c23);
                c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b3, c33);
            }
        }
    }

    const int tok_out_base = wg_m + m_half * 32;

    #define STORE_4TILES_Y(col_offset, cv0, cv1, cv2, cv3) do { \
        int out_col = wg_n + sg_in_half * 32 + (col_offset) + lane; \
        if (out_col < out_rows) { \
            float v0[8] = { (cv0).s0, (cv0).s1, (cv0).s2, (cv0).s3, (cv0).s4, (cv0).s5, (cv0).s6, (cv0).s7 }; \
            float v1[8] = { (cv1).s0, (cv1).s1, (cv1).s2, (cv1).s3, (cv1).s4, (cv1).s5, (cv1).s6, (cv1).s7 }; \
            float v2[8] = { (cv2).s0, (cv2).s1, (cv2).s2, (cv2).s3, (cv2).s4, (cv2).s5, (cv2).s6, (cv2).s7 }; \
            float v3[8] = { (cv3).s0, (cv3).s1, (cv3).s2, (cv3).s3, (cv3).s4, (cv3).s5, (cv3).s6, (cv3).s7 }; \
            for (int r = 0; r < 8; r++) { \
                if (tok_out_base + 0  + r < n_tok) y[(size_t)(tok_out_base + 0  + r) * ldy + out_col] = v0[r]; \
                if (tok_out_base + 8  + r < n_tok) y[(size_t)(tok_out_base + 8  + r) * ldy + out_col] = v1[r]; \
                if (tok_out_base + 16 + r < n_tok) y[(size_t)(tok_out_base + 16 + r) * ldy + out_col] = v2[r]; \
                if (tok_out_base + 24 + r < n_tok) y[(size_t)(tok_out_base + 24 + r) * ldy + out_col] = v3[r]; \
            } \
        } \
    } while (0)

    STORE_4TILES_Y(0,  c00, c10, c20, c30);
    STORE_4TILES_Y(8,  c01, c11, c21, c31);
    STORE_4TILES_Y(16, c02, c12, c22, c32);
    STORE_4TILES_Y(24, c03, c13, c23, c33);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_f16_gate_up_silu_64x64(
    __global const half * restrict A, int ld_a,
    __global const uint * restrict b_gate,
    __global const uint * restrict b_up,
    __global half * restrict dst, int ld_dst,
    int M, int K, int N, int act_type)
{
    __local uint slm_a[64][32];

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    const int m_half = sg_id >> 2;              /* 0 for sg 0..3; 1 for sg 4..7 */
    const int sg_in_half = sg_id & 3;           /* 0..3 */

    const int wg_m = (int)get_group_id(0) * 64; /* token offset along X */
    const int wg_n = (int)get_group_id(1) * 64; /* column offset along Y */

    const int b32 = (wg_n / 32) + (sg_in_half >> 1);
    const int sub_g0 = (sg_in_half & 1) ? 2 : 0;
    const int sub_g1 = sub_g0 + 1;

    const size_t b_block_stride = (size_t)(K >> 4) * 256;
    __global const uint *bg_block = b_gate + (size_t)b32 * b_block_stride;
    __global const uint *bu_block = b_up   + (size_t)b32 * b_block_stride;

    /* 8 accumulators for Gate, 8 for Up (16 total = 128 floats = 512 bytes) */
    float8 cg00 = 0.0f, cg01 = 0.0f;
    float8 cg10 = 0.0f, cg11 = 0.0f;
    float8 cg20 = 0.0f, cg21 = 0.0f;
    float8 cg30 = 0.0f, cg31 = 0.0f;

    float8 cu00 = 0.0f, cu01 = 0.0f;
    float8 cu10 = 0.0f, cu11 = 0.0f;
    float8 cu20 = 0.0f, cu21 = 0.0f;
    float8 cu30 = 0.0f, cu31 = 0.0f;

    const int k_tiles = K >> 6;

    for (int kt = 0; kt < k_tiles; kt++) {
        const int tok_row = lid;
        const int m_idx = wg_m + tok_row;
        if (m_idx < M) {
            __global const uint *src_u = (__global const uint *)(A + (size_t)m_idx * ld_a + (kt * 64));
            vstore8(vload8(0, src_u + 0),  0, &slm_a[tok_row][0]);
            vstore8(vload8(0, src_u + 8),  0, &slm_a[tok_row][8]);
            vstore8(vload8(0, src_u + 16), 0, &slm_a[tok_row][16]);
            vstore8(vload8(0, src_u + 24), 0, &slm_a[tok_row][24]);
        } else {
            uint8 zero = 0u;
            vstore8(zero, 0, &slm_a[tok_row][0]);
            vstore8(zero, 0, &slm_a[tok_row][8]);
            vstore8(zero, 0, &slm_a[tok_row][16]);
            vstore8(zero, 0, &slm_a[tok_row][24]);
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        const int tok_base = m_half * 32;

        #pragma unroll
        for (int step = 0; step < 4; step++) {
            const int kb = (kt * 4) + step;
            const int k_off = step * 8 + lane;

            __global const uint *cur_bg = bg_block + (size_t)kb * 256;
            __global const uint *cur_bu = bu_block + (size_t)kb * 256;

            int8 bg0 = as_int8(intel_sub_group_block_read8(cur_bg + sub_g0 * 64));
            int8 bg1 = as_int8(intel_sub_group_block_read8(cur_bg + sub_g1 * 64));
            int8 bu0 = as_int8(intel_sub_group_block_read8(cur_bu + sub_g0 * 64));
            int8 bu1 = as_int8(intel_sub_group_block_read8(cur_bu + sub_g1 * 64));

            int8 a0, a1, a2, a3;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                ((uint *)&a0)[r] = slm_a[tok_base + 0  + r][k_off];
                ((uint *)&a1)[r] = slm_a[tok_base + 8  + r][k_off];
                ((uint *)&a2)[r] = slm_a[tok_base + 16 + r][k_off];
                ((uint *)&a3)[r] = slm_a[tok_base + 24 + r][k_off];
            }

            cg00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg0, cg00);
            cg01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bg1, cg01);
            cg10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg0, cg10);
            cg11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bg1, cg11);
            cg20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, bg0, cg20);
            cg21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, bg1, cg21);
            cg30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, bg0, cg30);
            cg31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, bg1, cg31);

            cu00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bu0, cu00);
            cu01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bu1, cu01);
            cu10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bu0, cu10);
            cu11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bu1, cu11);
            cu20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, bu0, cu20);
            cu21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, bu1, cu21);
            cu30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, bu0, cu30);
            cu31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, bu1, cu31);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float8 act00 = act_mul8(cg00, cu00, act_type), act01 = act_mul8(cg01, cu01, act_type);
    float8 act10 = act_mul8(cg10, cu10, act_type), act11 = act_mul8(cg11, cu11, act_type);
    float8 act20 = act_mul8(cg20, cu20, act_type), act21 = act_mul8(cg21, cu21, act_type);
    float8 act30 = act_mul8(cg30, cu30, act_type), act31 = act_mul8(cg31, cu31, act_type);

    const int tok_out_base = wg_m + m_half * 32;
    const int col_out_base = wg_n + (sg_in_half >> 1) * 32 + ((sg_in_half & 1) ? 16 : 0);

    #define STORE_ACT2(col_offset, av0, av1, av2, av3) do { \
        int out_col = col_out_base + (col_offset) + lane; \
        if (out_col < N) { \
            float v0[8] = { (av0).s0, (av0).s1, (av0).s2, (av0).s3, (av0).s4, (av0).s5, (av0).s6, (av0).s7 }; \
            float v1[8] = { (av1).s0, (av1).s1, (av1).s2, (av1).s3, (av1).s4, (av1).s5, (av1).s6, (av1).s7 }; \
            float v2[8] = { (av2).s0, (av2).s1, (av2).s2, (av2).s3, (av2).s4, (av2).s5, (av2).s6, (av2).s7 }; \
            float v3[8] = { (av3).s0, (av3).s1, (av3).s2, (av3).s3, (av3).s4, (av3).s5, (av3).s6, (av3).s7 }; \
            for (int r = 0; r < 8; r++) { \
                if (tok_out_base + 0  + r < M) dst[(size_t)(tok_out_base + 0  + r) * ld_dst + out_col] = convert_half(v0[r]); \
                if (tok_out_base + 8  + r < M) dst[(size_t)(tok_out_base + 8  + r) * ld_dst + out_col] = convert_half(v1[r]); \
                if (tok_out_base + 16 + r < M) dst[(size_t)(tok_out_base + 16 + r) * ld_dst + out_col] = convert_half(v2[r]); \
                if (tok_out_base + 24 + r < M) dst[(size_t)(tok_out_base + 24 + r) * ld_dst + out_col] = convert_half(v3[r]); \
            } \
        } \
    } while (0)

    STORE_ACT2(0, act00, act10, act20, act30);
    STORE_ACT2(8, act01, act11, act21, act31);

    #undef STORE_ACT2
}


