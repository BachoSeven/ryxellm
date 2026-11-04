#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

/*
 * Fused FFN Gate + Up + SiLU Systolic GEMM
 * Tile: 64 tokens (M) x 64 columns (N)
 * Workgroup: 64 threads (8 sub-groups of 8 threads)
 * 16 accumulators per thread (8 Gate, 8 Up) = ZERO REGISTER SPILLS!
 *
 * Half 0 (subgroups 0..3): tokens 0..31
 *   sg 0: cols 0..15  (b32 = 0, sub_g 0,1) of Gate & Up
 *   sg 1: cols 16..31 (b32 = 0, sub_g 2,3) of Gate & Up
 *   sg 2: cols 32..47 (b32 = 1, sub_g 0,1) of Gate & Up
 *   sg 3: cols 48..63 (b32 = 1, sub_g 2,3) of Gate & Up
 * Half 1 (subgroups 4..7): tokens 32..63
 *   sg 4: cols 0..15  (b32 = 0, sub_g 0,1) of Gate & Up
 *   sg 5: cols 16..31 (b32 = 0, sub_g 2,3) of Gate & Up
 *   sg 6: cols 32..47 (b32 = 1, sub_g 0,1) of Gate & Up
 *   sg 7: cols 48..63 (b32 = 1, sub_g 2,3) of Gate & Up
 */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_f16_gate_up_silu_64x64(
    __global const half * restrict A, int ld_a,
    __global const uint * restrict b_gate,
    __global const uint * restrict b_up,
    __global half * restrict dst, int ld_dst,
    int M, int K, int N)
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

        int8 cur_bg0 = as_int8(intel_sub_group_block_read8(bg_block + (size_t)(kt * 4 + 0) * 256 + sub_g0 * 64));
        int8 cur_bg1 = as_int8(intel_sub_group_block_read8(bg_block + (size_t)(kt * 4 + 0) * 256 + sub_g1 * 64));
        int8 cur_bu0 = as_int8(intel_sub_group_block_read8(bu_block + (size_t)(kt * 4 + 0) * 256 + sub_g0 * 64));
        int8 cur_bu1 = as_int8(intel_sub_group_block_read8(bu_block + (size_t)(kt * 4 + 0) * 256 + sub_g1 * 64));

        #pragma unroll
        for (int step = 0; step < 4; step++) {
            const int k_off = step * 8 + lane;

            int8 next_bg0, next_bg1, next_bu0, next_bu1;
            if (step < 3) {
                const int next_kb = (kt * 4) + step + 1;
                __global const uint *next_bg = bg_block + (size_t)next_kb * 256;
                __global const uint *next_bu = bu_block + (size_t)next_kb * 256;
                next_bg0 = as_int8(intel_sub_group_block_read8(next_bg + sub_g0 * 64));
                next_bg1 = as_int8(intel_sub_group_block_read8(next_bg + sub_g1 * 64));
                next_bu0 = as_int8(intel_sub_group_block_read8(next_bu + sub_g0 * 64));
                next_bu1 = as_int8(intel_sub_group_block_read8(next_bu + sub_g1 * 64));
            }

            int8 a0, a1, a2, a3;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                ((uint *)&a0)[r] = slm_a[tok_base + 0  + r][k_off];
                ((uint *)&a1)[r] = slm_a[tok_base + 8  + r][k_off];
                ((uint *)&a2)[r] = slm_a[tok_base + 16 + r][k_off];
                ((uint *)&a3)[r] = slm_a[tok_base + 24 + r][k_off];
            }

            cg00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_bg0, cg00);
            cg01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_bg1, cg01);
            cg10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_bg0, cg10);
            cg11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_bg1, cg11);
            cg20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_bg0, cg20);
            cg21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_bg1, cg21);
            cg30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_bg0, cg30);
            cg31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_bg1, cg31);

            cu00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_bu0, cu00);
            cu01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_bu1, cu01);
            cu10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_bu0, cu10);
            cu11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_bu1, cu11);
            cu20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_bu0, cu20);
            cu21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_bu1, cu21);
            cu30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_bu0, cu30);
            cu31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_bu1, cu31);

            if (step < 3) {
                cur_bg0 = next_bg0; cur_bg1 = next_bg1;
                cur_bu0 = next_bu0; cur_bu1 = next_bu1;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #define SILU_OP(g, u) ((g) * native_recip(1.0f + native_exp(-(g))) * (u))

    float8 act00 = SILU_OP(cg00, cu00), act01 = SILU_OP(cg01, cu01);
    float8 act10 = SILU_OP(cg10, cu10), act11 = SILU_OP(cg11, cu11);
    float8 act20 = SILU_OP(cg20, cu20), act21 = SILU_OP(cg21, cu21);
    float8 act30 = SILU_OP(cg30, cu30), act31 = SILU_OP(cg31, cu31);

    #undef SILU_OP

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
