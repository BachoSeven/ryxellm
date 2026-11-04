#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

/*
 * Ultra-Throughput Intel Arc Hardware Systolic FP16 DPAS GEMM
 * Workgroup Tile: 64 tokens (M) x 128 columns (N)
 * 8 sub-groups of 8 threads = 64 threads per workgroup.
 * Half 0 (sub-groups 0..3): tokens 0..31, columns 0..127 (each sg computes 32 cols: 4 groups of 8).
 * Half 1 (sub-groups 4..7): tokens 32..63, columns 0..127 (each sg computes 32 cols: 4 groups of 8).
 * Accumulators per thread: 16 x float8 (128 floats = 512 bytes, 0 spills with 256 GRF).
 */

/* Workgroup tile: M = 128 tokens x N = 64 cols
 * Workgroup size: 64 threads (8 subgroups of 8 threads).
 * Arrangement: 4 subgroups along M (4 x 32 = 128 tokens) x 2 subgroups along N (2 x 32 = 64 cols).
 * Matrix B is reused 4 TIMES across the 128 tokens in the workgroup! */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_f16_systolic_128x64(
    __global const half * restrict A,
    __global const uint * restrict B,
    __global float * restrict C,
    int M, int K, int N, int ldc)
{
    __local uint slm_a[128][32]; /* 128 tokens x 64 halfs (32 uints) = 16 KB SLM */

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    const int m_quarter = sg_id >> 1;           /* 0..3: along M (each 32 tokens) */
    const int col_tile  = sg_id & 1;            /* 0..1: along N (each 32 cols) */

    const int wg_m = (int)get_group_id(1) * 128;/* token offset */
    const int wg_n = (int)get_group_id(0) * 64; /* column offset */

    const int col_grp0 = (wg_n + col_tile * 32) / 8;
    const int b32 = col_grp0 >> 2;
    const size_t b_block_stride = (size_t)(K >> 4) * 256;
    __global const uint *b_block = B + (size_t)b32 * b_block_stride;

    float8 c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float8 c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float8 c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float8 c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    const int k_tiles = K >> 6;

    for (int kt = 0; kt < k_tiles; kt++) {
        /* 64 threads load 128 rows (2 rows per thread) */
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            const int tok_row = pass * 64 + lid;
            const int m_idx = wg_m + tok_row;
            if (m_idx < M) {
                __global const uint *src_u = (__global const uint *)(A + (size_t)m_idx * K + (kt * 64));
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
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        const int tok_base = m_quarter * 32;

        #pragma unroll
        for (int step = 0; step < 4; step++) {
            const int kb = (kt * 4) + step;
            const int k_off = step * 8 + lane;

            __global const uint *bp = b_block + (size_t)kb * 256;
            int8 b0 = as_int8(intel_sub_group_block_read8(bp + 0));
            int8 b1 = as_int8(intel_sub_group_block_read8(bp + 64));
            int8 b2 = as_int8(intel_sub_group_block_read8(bp + 128));
            int8 b3 = as_int8(intel_sub_group_block_read8(bp + 192));

            int8 a0, a1, a2, a3;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                ((uint *)&a0)[r] = slm_a[tok_base + 0  + r][k_off];
                ((uint *)&a1)[r] = slm_a[tok_base + 8  + r][k_off];
                ((uint *)&a2)[r] = slm_a[tok_base + 16 + r][k_off];
                ((uint *)&a3)[r] = slm_a[tok_base + 24 + r][k_off];
            }

            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
            c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b2, c02);
            c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b3, c03);

            c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
            c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b2, c12);
            c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b3, c13);

            c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c20);
            c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c21);
            c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b2, c22);
            c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b3, c23);

            c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c30);
            c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c31);
            c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b2, c32);
            c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b3, c33);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int tok_out_base = wg_m + m_quarter * 32;
    const int col_out_base = wg_n + col_tile * 32;

    #define STORE_4TILES_128(col_offset, cv0, cv1, cv2, cv3) do { \
        int out_col = col_out_base + (col_offset) + lane; \
        if (out_col < N) { \
            float v0[8] = { (cv0).s0, (cv0).s1, (cv0).s2, (cv0).s3, (cv0).s4, (cv0).s5, (cv0).s6, (cv0).s7 }; \
            float v1[8] = { (cv1).s0, (cv1).s1, (cv1).s2, (cv1).s3, (cv1).s4, (cv1).s5, (cv1).s6, (cv1).s7 }; \
            float v2[8] = { (cv2).s0, (cv2).s1, (cv2).s2, (cv2).s3, (cv2).s4, (cv2).s5, (cv2).s6, (cv2).s7 }; \
            float v3[8] = { (cv3).s0, (cv3).s1, (cv3).s2, (cv3).s3, (cv3).s4, (cv3).s5, (cv3).s6, (cv3).s7 }; \
            for (int r = 0; r < 8; r++) { \
                if (tok_out_base + 0  + r < M) C[(size_t)(tok_out_base + 0  + r) * ldc + out_col] = v0[r]; \
                if (tok_out_base + 8  + r < M) C[(size_t)(tok_out_base + 8  + r) * ldc + out_col] = v1[r]; \
                if (tok_out_base + 16 + r < M) C[(size_t)(tok_out_base + 16 + r) * ldc + out_col] = v2[r]; \
                if (tok_out_base + 24 + r < M) C[(size_t)(tok_out_base + 24 + r) * ldc + out_col] = v3[r]; \
            } \
        } \
    } while (0)

    STORE_4TILES_128(0,  c00, c10, c20, c30);
    STORE_4TILES_128(8,  c01, c11, c21, c31);
    STORE_4TILES_128(16, c02, c12, c22, c32);
    STORE_4TILES_128(24, c03, c13, c23, c33);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_f16_systolic_64x128(
    __global const half * restrict A,   /* M tokens x K row-major */
    __global const uint * restrict B,   /* (N/8) groups x (K/16) slices x 64 uints */
    __global float * restrict C,        /* M tokens x N row-major */
    int M, int K, int N, int ldc)
{
    __local uint slm_a[64][32];

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    const int m_half = sg_id >> 2;              /* 0 for sg 0..3; 1 for sg 4..7 */
    const int sg_in_half = sg_id & 3;           /* 0..3 */

    const int wg_m = (int)get_group_id(0) * 64; /* token offset along X */
    const int wg_n = (int)get_group_id(1) * 128;/* column offset along Y */

    /* Sub-group handles 32 columns: 4 groups of 8 columns */
    const int col_grp0 = (wg_n + sg_in_half * 32) / 8;
    const int col_grp1 = col_grp0 + 1;
    const int col_grp2 = col_grp0 + 2;
    const int col_grp3 = col_grp0 + 3;

    /* Contiguous 32-column packing: 4 groups of 8 columns interleaved per kb:
     * offset = b32 * (K >> 4) * 256 + kb * 256 + group * 64 */
    const int b32 = col_grp0 >> 2;
    const size_t b_block_stride = (size_t)(K >> 4) * 256;
    __global const uint *b_block = B + (size_t)b32 * b_block_stride;

    /* 16 accumulator tiles (4 token tiles x 4 column tiles) */
    float8 c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float8 c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float8 c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float8 c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    const int k_tiles = K >> 6; /* outer K loop steps by 64 */

    for (int kt = 0; kt < k_tiles; kt++) {
        /* Vector load A into SLM */
        const int tok_row = lid;
        const int m_idx = wg_m + tok_row;
        if (m_idx < M) {
            __global const uint *src_u = (__global const uint *)(A + (size_t)m_idx * K + (kt * 64));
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

        /* Pipelined inner loop: prefetch block_read8 */
        int8 cur_b0 = as_int8(intel_sub_group_block_read8(b_block + (size_t)(kt * 4 + 0) * 256 + 0));
        int8 cur_b1 = as_int8(intel_sub_group_block_read8(b_block + (size_t)(kt * 4 + 0) * 256 + 64));
        int8 cur_b2 = as_int8(intel_sub_group_block_read8(b_block + (size_t)(kt * 4 + 0) * 256 + 128));
        int8 cur_b3 = as_int8(intel_sub_group_block_read8(b_block + (size_t)(kt * 4 + 0) * 256 + 192));

        #pragma unroll
        for (int step = 0; step < 4; step++) {
            const int k_off = step * 8 + lane;

            int8 next_b0, next_b1, next_b2, next_b3;
            if (step < 3) {
                const int next_kb = (kt * 4) + step + 1;
                __global const uint *next_bp = b_block + (size_t)next_kb * 256;
                next_b0 = as_int8(intel_sub_group_block_read8(next_bp + 0));
                next_b1 = as_int8(intel_sub_group_block_read8(next_bp + 64));
                next_b2 = as_int8(intel_sub_group_block_read8(next_bp + 128));
                next_b3 = as_int8(intel_sub_group_block_read8(next_bp + 192));
            }

            int8 a0, a1, a2, a3;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                ((uint *)&a0)[r] = slm_a[tok_base + 0  + r][k_off];
                ((uint *)&a1)[r] = slm_a[tok_base + 8  + r][k_off];
                ((uint *)&a2)[r] = slm_a[tok_base + 16 + r][k_off];
                ((uint *)&a3)[r] = slm_a[tok_base + 24 + r][k_off];
            }

            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b0, c00);
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b1, c01);
            c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b2, c02);
            c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0, cur_b3, c03);

            c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b0, c10);
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b1, c11);
            c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b2, c12);
            c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1, cur_b3, c13);

            c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b0, c20);
            c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b1, c21);
            c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b2, c22);
            c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2, cur_b3, c23);

            c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b0, c30);
            c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b1, c31);
            c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b2, c32);
            c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3, cur_b3, c33);

            if (step < 3) {
                cur_b0 = next_b0; cur_b1 = next_b1; cur_b2 = next_b2; cur_b3 = next_b3;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    /* Store output C */
    const int tok_out_base = wg_m + m_half * 32;

    #define STORE_4TILES(col_offset, cv0, cv1, cv2, cv3) do { \
        int out_col = wg_n + sg_in_half * 32 + (col_offset) + lane; \
        if (out_col < N) { \
            float v0[8] = { (cv0).s0, (cv0).s1, (cv0).s2, (cv0).s3, (cv0).s4, (cv0).s5, (cv0).s6, (cv0).s7 }; \
            float v1[8] = { (cv1).s0, (cv1).s1, (cv1).s2, (cv1).s3, (cv1).s4, (cv1).s5, (cv1).s6, (cv1).s7 }; \
            float v2[8] = { (cv2).s0, (cv2).s1, (cv2).s2, (cv2).s3, (cv2).s4, (cv2).s5, (cv2).s6, (cv2).s7 }; \
            float v3[8] = { (cv3).s0, (cv3).s1, (cv3).s2, (cv3).s3, (cv3).s4, (cv3).s5, (cv3).s6, (cv3).s7 }; \
            for (int r = 0; r < 8; r++) { \
                if (tok_out_base + 0  + r < M) C[(size_t)(tok_out_base + 0  + r) * ldc + out_col] = v0[r]; \
                if (tok_out_base + 8  + r < M) C[(size_t)(tok_out_base + 8  + r) * ldc + out_col] = v1[r]; \
                if (tok_out_base + 16 + r < M) C[(size_t)(tok_out_base + 16 + r) * ldc + out_col] = v2[r]; \
                if (tok_out_base + 24 + r < M) C[(size_t)(tok_out_base + 24 + r) * ldc + out_col] = v3[r]; \
            } \
        } \
    } while (0)

    STORE_4TILES(0,  c00, c10, c20, c30);
    STORE_4TILES(8,  c01, c11, c21, c31);
    STORE_4TILES(16, c02, c12, c22, c32);
    STORE_4TILES(24, c03, c13, c23, c33);
}
