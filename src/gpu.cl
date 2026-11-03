/* Intel Xe / Arc XMX systolic DPAS kernels for repacked Q4_0 x Q8_0 GEMM.
 *
 * Design invariants:
 *   1. Zero extra weight repacking: reads CPU repack_q4_0 [group_of_8][nb][c=0..3][r=0..7][4B]
 *      directly via 128-byte coalesced LSC block loads (intel_sub_group_block_read4) into DPAS src2.
 *   2. Workgroup SLM activation staging: unpacks Q8_0 activations once per workgroup into DPAS src1
 *      layout and reuses them across all subgroups (64..128 weight rows per workgroup).
 *   3. Fused 1..4 matrix dispatch: q+k+v+gate (4) and ffn_gate+ffn_up (2) execute in a single
 *      kernel launch with uniform per-workgroup matrix selection.
 *   4. Bit-identical IEEE-754 output to CPU dot8/dot16/gemm8/gemm16 (mul scale + fma block order). */

#define SELECT_TASK(wg) \
    __global const uchar *wqs = wqs0; \
    __global const half  *wd  = wd0;  \
    __global float       *y   = y0;   \
    int out_rows = out_rows4.s0, ldy = ldy4.s0, local_wg = (wg); \
    if ((wg) >= wg_end.s0) { \
        if ((wg) < wg_end.s1) { \
            wqs = wqs1; wd = wd1; y = y1; \
            out_rows = out_rows4.s1; ldy = ldy4.s1; local_wg = (wg) - wg_end.s0; \
        } else if ((wg) < wg_end.s2) { \
            wqs = wqs2; wd = wd2; y = y2; \
            out_rows = out_rows4.s2; ldy = ldy4.s2; local_wg = (wg) - wg_end.s1; \
        } else { \
            wqs = wqs3; wd = wd3; y = y3; \
            out_rows = out_rows4.s3; ldy = ldy4.s3; local_wg = (wg) - wg_end.s2; \
        } \
    }

#define WRITE_TILE8(t_base, v0, v1) do { \
    float a0[8] = { (v0).s0, (v0).s1, (v0).s2, (v0).s3, (v0).s4, (v0).s5, (v0).s6, (v0).s7 }; \
    float a1[8] = { (v1).s0, (v1).s1, (v1).s2, (v1).s3, (v1).s4, (v1).s5, (v1).s6, (v1).s7 }; \
    for (int m = 0; m < 8 && (t_base) + m < nbt; m++) { \
        __global float *yp = y + (size_t)(tb + (t_base) + m) * ldy; \
        if (row0 < out_rows) yp[row0] = a0[m]; \
        if (valid_g1 && row1 < out_rows) yp[row1] = a1[m]; \
    } \
} while (0)

/* Low-batch kernel (n_tok = 1..8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_xmx_slm8(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const uchar * restrict qa_bytes,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[16][8][8];
    __local float slm_d[16][8];
    __local int   slm_bias[16][8];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();       /* 0..3 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..31 */
    const int g0    = (local_wg * 4 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 8;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0 = 0.0f, s1 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int bk = nb - b0 < 16 ? nb - b0 : 16;
        for (int idx = lid; idx < bk * 8; idx += 32) {
            int bi = idx & 15, tm = idx >> 4;
            if (bi < bk && tm < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + tm) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][tm]    = *(__global const float *)ab;
                slm_bias[bi][tm] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][0][tm] = qu.s0; slm_q[bi][1][tm] = qu.s1;
                slm_q[bi][2][tm] = qu.s2; slm_q[bi][3][tm] = qu.s3;
                slm_q[bi][4][tm] = qu.s4; slm_q[bi][5][tm] = qu.s5;
                slm_q[bi][6][tm] = qu.s6; slm_q[bi][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][tm] = 0.0f; slm_bias[bi][tm] = 0;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][lk][tm] = 0;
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
                int8 qa0 = as_int8(vload8(0, &slm_q[bi][lane][0]));
                int8 bz0 = vload8(0, &slm_bias[bi][0]);
                float8 da0 = vload8(0, &slm_d[bi][0]);
                s0 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb0, bz0)), da0 * ws0, s0);
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    uint8 wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    float ws1 = (float)as_half(raw_s1);
                    s1 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb1, bz0)), da0 * ws1, s1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Mid-batch kernel (n_tok = 9..16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_xmx_slm16(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const uchar * restrict qa_bytes,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[16][2][8][8];
    __local float slm_d[16][16];
    __local int   slm_bias[16][16];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */
    const int g0    = (local_wg * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 16;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 16 ? n_tok - tb : 16;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int bk = nb - b0 < 16 ? nb - b0 : 16;
        for (int idx = lid; idx < bk * 16; idx += 64) {
            int bi = idx & 15, ti = idx >> 4;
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
                int8 qa0 = as_int8(vload8(0, &slm_q[bi][0][lane][0]));
                int8 bz0 = vload8(0, &slm_bias[bi][0]);
                float8 da0 = vload8(0, &slm_d[bi][0]);
                s00 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb0, bz0)), da0 * ws0, s00);
                if (valid_g1)
                    s10 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb1, bz0)), da0 * ws1, s10);
                if (nt_tiles > 1) {
                    int8 qa1 = as_int8(vload8(0, &slm_q[bi][1][lane][0]));
                    int8 bz1 = vload8(0, &slm_bias[bi][8]);
                    float8 da1 = vload8(0, &slm_d[bi][8]);
                    s01 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa1, wb0, bz1)), da1 * ws0, s01);
                    if (valid_g1)
                        s11 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa1, wb1, bz1)), da1 * ws1, s11);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}

/* High-throughput prefill kernel (n_tok >= 17): local_size = 64 (8 subgroups), 128 rows x 32 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_xmx_slm32(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const uchar * restrict qa_bytes,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][4][8][8];
    __local float slm_d[8][32];
    __local int   slm_bias[8][32];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */
    const int g0    = (local_wg * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 32;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 32 ? n_tok - tb : 32;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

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

                int8 qa0 = as_int8(vload8(0, &slm_q[bi][0][lane][0]));
                int8 bz0 = vload8(0, &slm_bias[bi][0]);
                float8 da0 = vload8(0, &slm_d[bi][0]);
                s00 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb0, bz0)), da0 * ws0, s00);
                if (valid_g1)
                    s10 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb1, bz0)), da0 * ws1, s10);

                if (nt_tiles > 1) {
                    int8 qa1 = as_int8(vload8(0, &slm_q[bi][1][lane][0]));
                    int8 bz1 = vload8(0, &slm_bias[bi][8]);
                    float8 da1 = vload8(0, &slm_d[bi][8]);
                    s01 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa1, wb0, bz1)), da1 * ws0, s01);
                    if (valid_g1)
                        s11 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa1, wb1, bz1)), da1 * ws1, s11);
                }
                if (nt_tiles > 2) {
                    int8 qa2 = as_int8(vload8(0, &slm_q[bi][2][lane][0]));
                    int8 bz2 = vload8(0, &slm_bias[bi][16]);
                    float8 da2 = vload8(0, &slm_d[bi][16]);
                    s02 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa2, wb0, bz2)), da2 * ws0, s02);
                    if (valid_g1)
                        s12 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa2, wb1, bz2)), da2 * ws1, s12);
                }
                if (nt_tiles > 3) {
                    int8 qa3 = as_int8(vload8(0, &slm_q[bi][3][lane][0]));
                    int8 bz3 = vload8(0, &slm_bias[bi][24]);
                    float8 da3 = vload8(0, &slm_d[bi][24]);
                    s03 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa3, wb0, bz3)), da3 * ws0, s03);
                    if (valid_g1)
                        s13 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa3, wb1, bz3)), da3 * ws1, s13);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8,  s01, s11);
    if (nt_tiles > 2) WRITE_TILE8(16, s02, s12);
    if (nt_tiles > 3) WRITE_TILE8(24, s03, s13);
}

/* Prefill high-throughput kernel (n_tok >= 33): local_size = 64 (8 subgroups), 128 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const uchar * restrict qa_bytes,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][8][8][8];
    __local float slm_d[8][64];
    __local int   slm_bias[8][64];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */
    const int g0    = (local_wg * 8 + sg_id) * 2;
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
 * Full-Pipeline Level Zero Elementwise & Activation Kernels
 * ========================================================================= */
typedef struct __attribute__((packed)) {
    float d;
    short sigma;
    char  qs[32];
} gpu_block_q8;

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void rmsnorm_quant(
    __global const float *x, int ldx,
    __global const float *w,
    __global uchar *qa_bytes, int qstride_bytes,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[64];
    const int lid = (int)get_local_id(0);
    __global const float *xt = x + (size_t)tok * ldx;

    float sum = 0.0f;
    for (int i = lid; i < E; i += 64) {
        float v = xt[i];
        sum += v * v;
    }
    slm_sum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) slm_sum[lid] += slm_sum[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_rms = rsqrt(slm_sum[0] / (float)E + eps);

    const int nb = E >> 5;
    for (int b = lid; b < nb; b += 64) {
        int i0 = b << 5;
        float norm_buf[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = xt[i0 + j] * inv_rms * w[i0 + j];
            norm_buf[j] = v;
            float av = fabs(v);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        __global gpu_block_q8 *out_b = (__global gpu_block_q8 *)(qa_bytes + (size_t)tok * qstride_bytes + (size_t)b * 40);
        out_b->d = d;
        int sig = 0;
        for (int j = 0; j < 32; j++) {
            char q = convert_char_rte(norm_buf[j] * id);
            out_b->qs[j] = q;
            sig += (int)q;
        }
        out_b->sigma = (short)sig;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void silu_mul_quant(
    __global const float *gate, int ld_gate,
    __global const float *up,   int ld_up,
    __global uchar *qa_bytes,   int qstride_bytes,
    int n_tok, int FF)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    const int lid = (int)get_local_id(0);
    __global const float *gt = gate + (size_t)tok * ld_gate;
    __global const float *ut = up   + (size_t)tok * ld_up;

    const int nb = FF >> 5;
    for (int b = lid; b < nb; b += 64) {
        int i0 = b << 5;
        float act_buf[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float g = gt[i0 + j];
            float u = ut[i0 + j];
            float silu_g = g / (1.0f + exp(-g));
            float v = silu_g * u;
            act_buf[j] = v;
            float av = fabs(v);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        __global gpu_block_q8 *out_b = (__global gpu_block_q8 *)(qa_bytes + (size_t)tok * qstride_bytes + (size_t)b * 40);
        out_b->d = d;
        int sig = 0;
        for (int j = 0; j < 32; j++) {
            char q = convert_char_rte(act_buf[j] * id);
            out_b->qs[j] = q;
            sig += (int)q;
        }
        out_b->sigma = (short)sig;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void postnorm_res(
    __global float *x, int ldx,
    __global const float *res, int ld_res,
    __global const float *w,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[64];
    const int lid = (int)get_local_id(0);
    __global float *xt = x + (size_t)tok * ldx;
    __global const float *rt = res + (size_t)tok * ld_res;

    float sum = 0.0f;
    for (int i = lid; i < E; i += 64) {
        float v = rt[i];
        sum += v * v;
    }
    slm_sum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) slm_sum[lid] += slm_sum[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_rms = rsqrt(slm_sum[0] / (float)E + eps);

    for (int i = lid; i < E; i += 64) {
        xt[i] += (rt[i] * inv_rms) * w[i];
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

    const int lid = (int)get_local_id(0);
    __global const float *st = src + (size_t)tok * ld_src;

    const int nb = K >> 5;
    for (int b = lid; b < nb; b += 64) {
        int i0 = b << 5;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float av = fabs(st[i0 + j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        __global gpu_block_q8 *out_b = (__global gpu_block_q8 *)(qa_bytes + (size_t)tok * qstride_bytes + (size_t)b * 40);
        out_b->d = d;
        int sig = 0;
        for (int j = 0; j < 32; j++) {
            char q = convert_char_rte(st[i0 + j] * id);
            out_b->qs[j] = q;
            sig += (int)q;
        }
        out_b->sigma = (short)sig;
    }
}

__kernel void short_conv_1d(
    __global const float *in, int ld_in,
    __global float *out, int ld_out,
    __global float *conv_state,
    __global const float *conv_w,
    int n_tok, int E, int K)
{
    const int ch = (int)get_global_id(0);
    if (ch >= E) return;

    __global float *st = conv_state;
    __global const float *w = conv_w + (size_t)ch * K;
    float hist[16];
    for (int k = 0; k < K - 1; k++) hist[k] = st[(size_t)k * E + ch];

    for (int t = 0; t < n_tok; t++) {
        __global const float *row = in + (size_t)t * ld_in;
        float cur = row[ch] * row[2 * E + ch];
        float acc = 0.0f;
        for (int k = 0; k < K - 1; k++) acc = fma(w[k], hist[k], acc);
        acc = fma(w[K - 1], cur, acc);
        out[(size_t)t * ld_out + ch] = row[E + ch] * acc;
        for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
        hist[K - 2] = cur;
    }
    for (int k = 0; k < K - 1; k++) st[(size_t)k * E + ch] = hist[k];
}

/* Fused Q/K per-head RMSNorm, Rotary Position Embedding (RoPE), and FP16 KV-Cache Store. */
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
    int n_tok, int H, int KV, int D, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    const int lid = (int)get_local_id(0); // 0..63
    const int p = pos0 + tok;
    const float a = (float)p * ifreq[lid];
    const float cs = cos(a), sn = sin(a);
    __local float slm_sum[64];

    // Normalize and rotate all H query heads
    for (int h = 0; h < H; h++) {
        __global float *qh = q + (size_t)tok * ld_q + (size_t)h * D;
        float x0 = qh[lid], x1 = qh[lid + 64];
        slm_sum[lid] = x0 * x0 + x1 * x1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 32; s > 0; s >>= 1) {
            if (lid < s) slm_sum[lid] += slm_sum[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv_rms = rsqrt(slm_sum[0] / (float)D + eps);
        barrier(CLK_LOCAL_MEM_FENCE);

        x0 = x0 * inv_rms * q_norm[lid];
        x1 = x1 * inv_rms * q_norm[lid + 64];
        qh[lid]      = x0 * cs - x1 * sn;
        qh[lid + 64] = x0 * sn + x1 * cs;
    }

    // Normalize and rotate all KV heads, then write K and V into circular/linear KV cache
    const int slot = win > 0 ? (p % cap_a) : p;
    for (int kvh = 0; kvh < KV; kvh++) {
        __global float *kh = k + (size_t)tok * ld_k + (size_t)kvh * D;
        float k0 = kh[lid], k1 = kh[lid + 64];
        slm_sum[lid] = k0 * k0 + k1 * k1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 32; s > 0; s >>= 1) {
            if (lid < s) slm_sum[lid] += slm_sum[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv_rms = rsqrt(slm_sum[0] / (float)D + eps);
        barrier(CLK_LOCAL_MEM_FENCE);

        k0 = k0 * inv_rms * k_norm[lid];
        k1 = k1 * inv_rms * k_norm[lid + 64];
        float rot_k0 = k0 * cs - k1 * sn;
        float rot_k1 = k0 * sn + k1 * cs;
        kh[lid]      = rot_k0;
        kh[lid + 64] = rot_k1;

        const size_t off = ((size_t)slot * KV + kvh) * D;
        kc[off + lid]      = convert_half(rot_k0);
        kc[off + lid + 64] = convert_half(rot_k1);

        __global const float *vh = v + (size_t)tok * ld_v + (size_t)kvh * D;
        vc[off + lid]      = convert_half(vh[lid]);
        vc[off + lid + 64] = convert_half(vh[lid + 64]);
    }
}

/* Causal FlashAttention with Online Softmax and GQA Sigmoid Gating.
 * Workgroup size = 8 (1 sub-group per head), computing 128 elements via hardware sub-group reduction. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D)
{
    const int h = (int)get_group_id(0);   // query head 0..H-1
    const int t = (int)get_group_id(1);   // query token 0..n_tok-1
    if (h >= H || t >= n_tok) return;

    const int lane = (int)get_sub_group_local_id(); // 0..7
    const int kvh = h / (H / KV);                   // GQA head mapping
    const int p = pos0 + t;
    const int k_start = win > 0 ? (p + 1 - win > 0 ? p + 1 - win : 0) : 0;
    const int k_end   = p + 1;

    const int i0 = lane * 8;
    const int i1 = i0 + 64;

    __global const float *qh = q + (size_t)t * ld_q + (size_t)h * D;
    const float8 q0 = vload8(0, qh + i0);
    const float8 q1 = vload8(0, qh + i1);

    float8 acc0 = 0.0f, acc1 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    for (int k = k_start; k < k_end; k++) {
        const int slot = win > 0 ? (k % cap_a) : k;
        const size_t kv_off = ((size_t)slot * KV + kvh) * D;
        float8 k0 = convert_float8(vload8(0, (__global const half *)(kc + kv_off + i0)));
        float8 k1 = convert_float8(vload8(0, (__global const half *)(kc + kv_off + i1)));

        float dot_p = dot(q0.s0123, k0.s0123) + dot(q0.s4567, k0.s4567) +
                      dot(q1.s0123, k1.s0123) + dot(q1.s4567, k1.s4567);

        float score = sub_group_broadcast(sub_group_reduce_add(dot_p), 0u) * scale;

        float m_new = score > m ? score : m;
        float alpha = exp(m - m_new);
        float beta  = exp(score - m_new);
        l = l * alpha + beta;
        m = m_new;

        float8 v0 = convert_float8(vload8(0, (__global const half *)(vc + kv_off + i0)));
        float8 v1 = convert_float8(vload8(0, (__global const half *)(vc + kv_off + i1)));
        acc0 = acc0 * alpha + v0 * beta;
        acc1 = acc1 * alpha + v1 * beta;
    }

    float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    float g_val = gate[(size_t)t * ld_gate + h];
    float sig = 1.0f / (1.0f + exp(-g_val));
    float sc = inv_l * sig;

    __global float *out_h = out + (size_t)t * ld_out + (size_t)h * D;
    vstore8(acc0 * sc, 0, out_h + i0);
    vstore8(acc1 * sc, 0, out_h + i1);
}
