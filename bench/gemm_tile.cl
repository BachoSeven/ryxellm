/* Parameterized tile-scaling kernels for Q4_0 repacked GEMM.
 * Compares ttile = 32, 64, 128, 256. */

#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

#define WRITE_TILE8(t_base, v0, v1) do { \
    float a0[8] = { (v0).s0, (v0).s1, (v0).s2, (v0).s3, (v0).s4, (v0).s5, (v0).s6, (v0).s7 }; \
    float a1[8] = { (v1).s0, (v1).s1, (v1).s2, (v1).s3, (v1).s4, (v1).s5, (v1).s6, (v1).s7 }; \
    for (int m = 0; m < 8 && (t_base) + m < nbt; m++) { \
        __global float *yp = y + (size_t)(tb + (t_base) + m) * ldy; \
        if (row0 < out_rows) yp[row0] = a0[m]; \
        if (valid_g1 && row1 < out_rows) yp[row1] = a1[m]; \
    } \
} while (0)

/* =========================================================================
 * Tile 32 (Baseline)
 * ========================================================================= */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_tile32(
    __global const uchar *wqs, __global const half *wd, __global float *y,
    __global const uchar * restrict qa_bytes,
    int out_rows, int ldy, int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][4][8][8];
    __local float slm_d[8][32];
    __local int   slm_bias[8][32];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (get_group_id(0) * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 32;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 32 ? n_tok - tb : 32;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float8 s1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        for (int idx = lid; idx < bk * 32; idx += 64) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti]    = *(__global const float *)ab;
                slm_bias[bi][ti] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f; slm_bias[bi][ti] = 0;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                uint8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }
                for (int t = 0; t < nt_tiles; t++) {
                    int8 qa = as_int8(vload8(0, &slm_q[bi][t][lane][0]));
                    int8 bz = vload8(0, &slm_bias[bi][t * 8]);
                    float8 da = vload8(0, &slm_d[bi][t * 8]);
                    s0[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb0, bz)), da * ws0, s0[t]);
                    if (valid_g1)
                        s1[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb1, bz)), da * ws1, s1[t]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    for (int t = 0; t < nt_tiles; t++) {
        WRITE_TILE8(t * 8, s0[t], s1[t]);
    }
}

/* =========================================================================
 * Tile 64
 * ========================================================================= */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_tile64(
    __global const uchar *wqs, __global const half *wd, __global float *y,
    __global const uchar * restrict qa_bytes,
    int out_rows, int ldy, int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][8][8][8];
    __local float slm_d[8][64];
    __local int   slm_bias[8][64];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (get_group_id(0) * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float8 s1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        for (int idx = lid; idx < bk * 64; idx += 64) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti]    = *(__global const float *)ab;
                slm_bias[bi][ti] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f; slm_bias[bi][ti] = 0;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                uint8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }
                for (int t = 0; t < nt_tiles; t++) {
                    int8 qa = as_int8(vload8(0, &slm_q[bi][t][lane][0]));
                    int8 bz = vload8(0, &slm_bias[bi][t * 8]);
                    float8 da = vload8(0, &slm_d[bi][t * 8]);
                    s0[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb0, bz)), da * ws0, s0[t]);
                    if (valid_g1)
                        s1[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb1, bz)), da * ws1, s1[t]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    for (int t = 0; t < nt_tiles; t++) {
        WRITE_TILE8(t * 8, s0[t], s1[t]);
    }
}

/* =========================================================================
 * Tile 64 (Optimized Unrolled)
 * ========================================================================= */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_tile64_opt(
    __global const uchar *wqs, __global const half *wd, __global float *y,
    __global const uchar * restrict qa_bytes,
    int out_rows, int ldy, int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][8][8][8];
    __local float slm_d[8][64];
    __local int   slm_bias[8][64];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (get_group_id(0) * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float8 s1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        for (int idx = lid; idx < bk * 64; idx += 64) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti]    = *(__global const float *)ab;
                slm_bias[bi][ti] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f; slm_bias[bi][ti] = 0;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                uint8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt_tiles) {
                        int8 qa = as_int8(vload8(0, &slm_q[bi][t][lane][0]));
                        int8 bz = vload8(0, &slm_bias[bi][t * 8]);
                        float8 da = vload8(0, &slm_d[bi][t * 8]);
                        s0[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb0, bz)), da * ws0, s0[t]);
                        if (valid_g1)
                            s1[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb1, bz)), da * ws1, s1[t]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    for (int t = 0; t < nt_tiles; t++) {
        WRITE_TILE8(t * 8, s0[t], s1[t]);
    }
}

/* =========================================================================
 * Tile 64 (Optimized Token-First Cache-Resident: Dim 0 = Tokens, Dim 1 = Rows)
 * ========================================================================= */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_tile64_tokfirst(
    __global const uchar *wqs, __global const half *wd, __global float *y,
    __global const uchar * restrict qa_bytes,
    int out_rows, int ldy, int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][8][8][8];
    __local float slm_d[8][64];
    __local int   slm_bias[8][64];

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    /* SWAPPED: Dim 0 is token tile (walked fastest), Dim 1 is row group */
    const int tb    = (int)get_group_id(0) * 64;
    const int g0    = (get_group_id(1) * 8 + sg_id) * 2;

    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float8 s1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        for (int idx = lid; idx < bk * 64; idx += 64) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti]    = *(__global const float *)ab;
                slm_bias[bi][ti] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f; slm_bias[bi][ti] = 0;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                uint8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt_tiles) {
                        int8 qa = as_int8(vload8(0, &slm_q[bi][t][lane][0]));
                        int8 bz = vload8(0, &slm_bias[bi][t * 8]);
                        float8 da = vload8(0, &slm_d[bi][t * 8]);
                        s0[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb0, bz)), da * ws0, s0[t]);
                        if (valid_g1)
                            s1[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb1, bz)), da * ws1, s1[t]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    for (int t = 0; t < nt_tiles; t++) {
        WRITE_TILE8(t * 8, s0[t], s1[t]);
    }
}

/* =========================================================================
 * Tile 64 (r64: 32 threads / 4 sub-groups, 64 rows x 64 tokens)
 * ========================================================================= */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_tile64_r64(
    __global const uchar *wqs, __global const half *wd, __global float *y,
    __global const uchar * restrict qa_bytes,
    int out_rows, int ldy, int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][8][8][8];
    __local float slm_d[8][64];
    __local int   slm_bias[8][64];

    const int sg_id = get_sub_group_id();       /* 0..3 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..31 */
    const int g0    = (get_group_id(0) * 4 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float8 s1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        for (int idx = lid; idx < bk * 64; idx += 32) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti]    = *(__global const float *)ab;
                slm_bias[bi][ti] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f; slm_bias[bi][ti] = 0;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                uint8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt_tiles) {
                        int8 qa = as_int8(vload8(0, &slm_q[bi][t][lane][0]));
                        int8 bz = vload8(0, &slm_bias[bi][t * 8]);
                        float8 da = vload8(0, &slm_d[bi][t * 8]);
                        s0[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb0, bz)), da * ws0, s0[t]);
                        if (valid_g1)
                            s1[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb1, bz)), da * ws1, s1[t]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    for (int t = 0; t < nt_tiles; t++) {
        WRITE_TILE8(t * 8, s0[t], s1[t]);
    }
}

/* =========================================================================
 * Tile 128
 * ========================================================================= */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_tile128(
    __global const uchar *wqs, __global const half *wd, __global float *y,
    __global const uchar * restrict qa_bytes,
    int out_rows, int ldy, int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][16][8][8];
    __local float slm_d[8][128];
    __local int   slm_bias[8][128];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (get_group_id(0) * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 128;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 128 ? n_tok - tb : 128;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0[16] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                      0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float8 s1[16] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                      0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        for (int idx = lid; idx < bk * 128; idx += 64) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti]    = *(__global const float *)ab;
                slm_bias[bi][ti] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f; slm_bias[bi][ti] = 0;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                uint8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }
                for (int t = 0; t < nt_tiles; t++) {
                    int8 qa = as_int8(vload8(0, &slm_q[bi][t][lane][0]));
                    int8 bz = vload8(0, &slm_bias[bi][t * 8]);
                    float8 da = vload8(0, &slm_d[bi][t * 8]);
                    s0[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb0, bz)), da * ws0, s0[t]);
                    if (valid_g1)
                        s1[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb1, bz)), da * ws1, s1[t]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    for (int t = 0; t < nt_tiles; t++) {
        WRITE_TILE8(t * 8, s0[t], s1[t]);
    }
}

/* =========================================================================
 * Tile 256 (bk = 4, 32 tiles x 8 tokens)
 * ========================================================================= */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_tile256(
    __global const uchar *wqs, __global const half *wd, __global float *y,
    __global const uchar * restrict qa_bytes,
    int out_rows, int ldy, int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[4][32][8][8];
    __local float slm_d[4][256];
    __local int   slm_bias[4][256];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (get_group_id(0) * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 256;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 256 ? n_tok - tb : 256;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0[32] = { 0.0f };
    float8 s1[32] = { 0.0f };

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < bk * 256; idx += 64) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti]    = *(__global const float *)ab;
                slm_bias[bi][ti] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f; slm_bias[bi][ti] = 0;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                uint8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }
                for (int t = 0; t < nt_tiles; t++) {
                    int8 qa = as_int8(vload8(0, &slm_q[bi][t][lane][0]));
                    int8 bz = vload8(0, &slm_bias[bi][t * 8]);
                    float8 da = vload8(0, &slm_d[bi][t * 8]);
                    s0[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb0, bz)), da * ws0, s0[t]);
                    if (valid_g1)
                        s1[t] = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa, wb1, bz)), da * ws1, s1[t]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    for (int t = 0; t < nt_tiles; t++) {
        WRITE_TILE8(t * 8, s0[t], s1[t]);
    }
}
