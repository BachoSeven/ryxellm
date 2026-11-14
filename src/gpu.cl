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
        for (int idx = lid; idx < 128; idx += 32) {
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

/* Low-batch Q4_1 kernel (w = d * q + m): local_size = 32, 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_xmx_slm8(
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
    __local float slm_dsig[16][8];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 4 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 8;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 16;
    __global const half *dp1 = dp0 + (size_t)nb * 16;

    float8 s0 = 0.0f, s1 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int bk = nb - b0 < 16 ? nb - b0 : 16;
        for (int idx = lid; idx < 128; idx += 32) {
            int bi = idx & 15, tm = idx >> 4;
            if (bi < bk && tm < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + tm) * qstride_bytes + (size_t)(b0 + bi) * 40;
                float da = *(__global const float *)ab;
                slm_d[bi][tm] = da;
                slm_dsig[bi][tm] = da * (float)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][0][tm] = qu.s0; slm_q[bi][1][tm] = qu.s1;
                slm_q[bi][2][tm] = qu.s2; slm_q[bi][3][tm] = qu.s3;
                slm_q[bi][4][tm] = qu.s4; slm_q[bi][5][tm] = qu.s5;
                slm_q[bi][6][tm] = qu.s6; slm_q[bi][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][tm] = 0.0f; slm_dsig[bi][tm] = 0.0f;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                int8 qa0 = as_int8(vload8(0, &slm_q[bi][lane][0]));
                float8 da0 = vload8(0, &slm_d[bi][0]);
                float8 dsig0 = vload8(0, &slm_dsig[bi][0]);
                s0 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb0, (int8)(0))), da0 * ws0, fma(dsig0, wm0, s0));
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    uint8 wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    s1 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb1, (int8)(0))), da0 * ws1, fma(dsig0, wm1, s1));
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Low-batch Q5_K kernel (256-elem superblocks = 8x32 sub-blocks): local_size = 32, 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q5_k_xmx_slm8(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const uchar * restrict qa_bytes,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][8][8];
    __local float slm_d[8][8];
    __local float slm_dsig[8][8];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 4 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 8;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;
    const int nb_k = nb >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 160);
    __global const uint *wp1 = wp0 + (size_t)nb * 40;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb_k * 80;
    __global const ushort *dp1 = dp0 + (size_t)nb_k * 80;

    float8 s0 = 0.0f, s1 = 0.0f;
    for (int kb = 0; kb < nb_k; kb++) {
        const int b0 = kb * 8;
        for (int idx = lid; idx < 64; idx += 32) {
            int bi = idx & 7, tm = idx >> 3;
            if (tm < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + tm) * qstride_bytes + (size_t)(b0 + bi) * 40;
                float da = *(__global const float *)ab;
                slm_d[bi][tm] = da;
                slm_dsig[bi][tm] = da * (float)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][0][tm] = qu.s0; slm_q[bi][1][tm] = qu.s1;
                slm_q[bi][2][tm] = qu.s2; slm_q[bi][3][tm] = qu.s3;
                slm_q[bi][4][tm] = qu.s4; slm_q[bi][5][tm] = qu.s5;
                slm_q[bi][6][tm] = qu.s6; slm_q[bi][7][tm] = qu.s7;
            } else {
                slm_d[bi][tm] = 0.0f; slm_dsig[bi][tm] = 0.0f;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            const float d0  = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80));
            const float dm0 = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80 + 8));
            float d1 = 0.0f, dm1 = 0.0f;
            if (valid_g1) {
                d1  = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80));
                dm1 = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80 + 8));
            }
            for (int sb = 0; sb < 8; sb++) {
                const int b = b0 + sb;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 40);
                uint  qh0 = intel_sub_group_block_read(wp0 + (size_t)b * 40 + 32);
                uint4 m4l0 = (uint4)(qh0 & 0xFu, (qh0 >> 4) & 0xFu, (qh0 >> 8) & 0xFu, (qh0 >> 12) & 0xFu);
                uint4 m4h0 = (uint4)((qh0 >> 16) & 0xFu, (qh0 >> 20) & 0xFu, (qh0 >> 24) & 0xFu, (qh0 >> 28) & 0xFu);
                uint8 wb0 = (uint8)((pk0 & 0x0f0f0f0fu) | ((m4l0 * 0x02040810u) & 0x10101010u),
                                    ((pk0 >> 4) & 0x0f0f0f0fu) | ((m4h0 * 0x02040810u) & 0x10101010u));
                ushort scm0 = intel_sub_group_block_read_us(dp0 + (size_t)kb * 80 + 16 + sb * 8);
                float ws0 = d0 * (float)(scm0 & 0xFFu);
                float wm0 = dm0 * (float)(scm0 >> 8);
                int8 qa0 = as_int8(vload8(0, &slm_q[sb][lane][0]));
                float8 da0 = vload8(0, &slm_d[sb][0]);
                float8 dsig0 = vload8(0, &slm_dsig[sb][0]);
                s0 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb0, (int8)(0))), da0 * ws0, fma(dsig0, -wm0, s0));
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 40);
                    uint  qh1 = intel_sub_group_block_read(wp1 + (size_t)b * 40 + 32);
                    uint4 m4l1 = (uint4)(qh1 & 0xFu, (qh1 >> 4) & 0xFu, (qh1 >> 8) & 0xFu, (qh1 >> 12) & 0xFu);
                    uint4 m4h1 = (uint4)((qh1 >> 16) & 0xFu, (qh1 >> 20) & 0xFu, (qh1 >> 24) & 0xFu, (qh1 >> 28) & 0xFu);
                    uint8 wb1 = (uint8)((pk1 & 0x0f0f0f0fu) | ((m4l1 * 0x02040810u) & 0x10101010u),
                                        ((pk1 >> 4) & 0x0f0f0f0fu) | ((m4h1 * 0x02040810u) & 0x10101010u));
                    ushort scm1 = intel_sub_group_block_read_us(dp1 + (size_t)kb * 80 + 16 + sb * 8);
                    float ws1 = d1 * (float)(scm1 & 0xFFu);
                    float wm1 = dm1 * (float)(scm1 >> 8);
                    s1 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb1, (int8)(0))), da0 * ws1, fma(dsig0, -wm1, s1));
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Low-batch Q8_0 kernel (n_tok = 1..8, or arbitrary n_tok via Y-tiling): local_size = 32, 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q8_xmx_slm8(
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

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();       /* 0..3 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..31 */
    const int g0    = (local_wg * 4 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 8;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);
    __global const uint *wp1 = wp0 + (size_t)nb * 64;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0 = 0.0f, s1 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int bk = nb - b0 < 16 ? nb - b0 : 16;
        for (int idx = lid; idx < 128; idx += 32) {
            int bi = idx & 15, tm = idx >> 4;
            if (bi < bk && tm < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + tm) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][tm] = *(__global const float *)ab;
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][0][tm] = qu.s0; slm_q[bi][1][tm] = qu.s1;
                slm_q[bi][2][tm] = qu.s2; slm_q[bi][3][tm] = qu.s3;
                slm_q[bi][4][tm] = qu.s4; slm_q[bi][5][tm] = qu.s5;
                slm_q[bi][6][tm] = qu.s6; slm_q[bi][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][tm] = 0.0f;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                int8 wb0 = as_int8((uint8)(lo0, hi0));
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                int8 qa0 = as_int8(vload8(0, &slm_q[bi][lane][0]));
                float8 da0 = vload8(0, &slm_d[bi][0]);
                s0 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa0, wb0, (int8)(0))), da0 * ws0, s0);
                if (valid_g1) {
                    uint4 lo1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64);
                    uint4 hi1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64 + 32);
                    int8 wb1 = as_int8((uint8)(lo1, hi1));
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    float ws1 = (float)as_half(raw_s1);
                    s1 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa0, wb1, (int8)(0))), da0 * ws1, s1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

#define UNPACK_Q4_I8(pk) as_int8((uint8)( \
    (((pk) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u, \
    ((((pk) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u))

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
        for (int idx = lid; idx < 256; idx += 64) {
            int bi = idx & 15, ti = idx >> 4;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti] = *(__global const float *)ab;
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                int8 wb0 = UNPACK_Q4_I8(pk0);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                int8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = UNPACK_Q4_I8(pk1);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }
                int8 qa0 = as_int8(vload8(0, &slm_q[bi][0][lane][0]));
                float8 da0 = vload8(0, &slm_d[bi][0]);
                s00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa0, wb0, (int8)0)), da0 * ws0, s00);
                if (valid_g1)
                    s10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa0, wb1, (int8)0)), da0 * ws1, s10);
                if (nt_tiles > 1) {
                    int8 qa1 = as_int8(vload8(0, &slm_q[bi][1][lane][0]));
                    float8 da1 = vload8(0, &slm_d[bi][8]);
                    s01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa1, wb0, (int8)0)), da1 * ws0, s01);
                    if (valid_g1)
                        s11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa1, wb1, (int8)0)), da1 * ws1, s11);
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
        for (int idx = lid; idx < 256; idx += 64) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti] = *(__global const float *)ab;
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][tile][0][tm] = qu.s0; slm_q[bi][tile][1][tm] = qu.s1;
                slm_q[bi][tile][2][tm] = qu.s2; slm_q[bi][tile][3][tm] = qu.s3;
                slm_q[bi][tile][4][tm] = qu.s4; slm_q[bi][tile][5][tm] = qu.s5;
                slm_q[bi][tile][6][tm] = qu.s6; slm_q[bi][tile][7][tm] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][tile][lk][tm] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                int8 wb0 = UNPACK_Q4_I8(pk0);
                ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                float ws0 = (float)as_half(raw_s0);
                int8 wb1; float ws1 = 0.0f;
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    wb1 = UNPACK_Q4_I8(pk1);
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    ws1 = (float)as_half(raw_s1);
                }

                int8 qa0 = as_int8(vload8(0, &slm_q[bi][0][lane][0]));
                float8 da0 = vload8(0, &slm_d[bi][0]);
                s00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa0, wb0, (int8)0)), da0 * ws0, s00);
                if (valid_g1)
                    s10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa0, wb1, (int8)0)), da0 * ws1, s10);

                if (nt_tiles > 1) {
                    int8 qa1 = as_int8(vload8(0, &slm_q[bi][1][lane][0]));
                    float8 da1 = vload8(0, &slm_d[bi][8]);
                    s01 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa1, wb0, (int8)0)), da1 * ws0, s01);
                    if (valid_g1)
                        s11 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa1, wb1, (int8)0)), da1 * ws1, s11);
                }
                if (nt_tiles > 2) {
                    int8 qa2 = as_int8(vload8(0, &slm_q[bi][2][lane][0]));
                    float8 da2 = vload8(0, &slm_d[bi][16]);
                    s02 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa2, wb0, (int8)0)), da2 * ws0, s02);
                    if (valid_g1)
                        s12 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa2, wb1, (int8)0)), da2 * ws1, s12);
                }
                if (nt_tiles > 3) {
                    int8 qa3 = as_int8(vload8(0, &slm_q[bi][3][lane][0]));
                    float8 da3 = vload8(0, &slm_d[bi][24]);
                    s03 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa3, wb0, (int8)0)), da3 * ws0, s03);
                    if (valid_g1)
                        s13 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(qa3, wb1, (int8)0)), da3 * ws1, s13);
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

/* Prefill high-throughput kernel (n_tok >= 33): local_size = 64 (8x1 subgroups), 128 rows x 64 tokens per WG.
 * Converts U4 nibbles -> signed I8 [-8..+7] in-register to eliminate slm_bias and use i8*i8 DPAS (0 bias load). */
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
    __local uint  slm_q[8][512];
    __local float slm_d[8][64];

    SELECT_TASK((int)get_group_id(1));

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */
    const int g0    = (local_wg * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(0) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define SLM64_I8_PAIR(bi_idx, tA, tB, a0, b0v, a1, b1v) do { \
    int8 _q0 = as_int8(vload8(0, &slm_q[(bi_idx)][((tA) << 6) | (lane << 3)])); \
    int8 _q1 = as_int8(vload8(0, &slm_q[(bi_idx)][((tB) << 6) | (lane << 3)])); \
    int8 _d0 = intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb0, (int8)0); \
    int8 _d1 = intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb1, (int8)0); \
    int8 _d2 = intel_sub_group_i8_i8_matrix_mad_k32(_q1, wb0, (int8)0); \
    int8 _d3 = intel_sub_group_i8_i8_matrix_mad_k32(_q1, wb1, (int8)0); \
    float8 _da0 = vload8(0, &slm_d[(bi_idx)][(tA) * 8]); \
    float8 _da1 = vload8(0, &slm_d[(bi_idx)][(tB) * 8]); \
    (a0)  = fma(convert_float8(_d0), _da0 * ws0, (a0)); \
    (b0v) = fma(convert_float8(_d1), _da0 * ws1, (b0v)); \
    (a1)  = fma(convert_float8(_d2), _da1 * ws0, (a1)); \
    (b1v) = fma(convert_float8(_d3), _da1 * ws1, (b1v)); \
} while (0)

#define SLM64_I8_STEP1(bi_idx, t_idx, a0) do { \
    int8 _q  = as_int8(vload8(0, &slm_q[(bi_idx)][((t_idx) << 6) | (lane << 3)])); \
    int8 _d0 = intel_sub_group_i8_i8_matrix_mad_k32(_q, wb0, (int8)0); \
    float8 _da = vload8(0, &slm_d[(bi_idx)][(t_idx) * 8]); \
    (a0) = fma(convert_float8(_d0), _da * ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        for (int idx = lid; idx < 512; idx += 64) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | tm;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti] = *(__global const float *)ab;
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][qoff +  0] = qu.s0; slm_q[bi][qoff +  8] = qu.s1;
                slm_q[bi][qoff + 16] = qu.s2; slm_q[bi][qoff + 24] = qu.s3;
                slm_q[bi][qoff + 32] = qu.s4; slm_q[bi][qoff + 40] = qu.s5;
                slm_q[bi][qoff + 48] = qu.s6; slm_q[bi][qoff + 56] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][qoff + (lk << 3)] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                if (nt_tiles == 8) {
                    for (int bi = 0; bi < bk; bi++) {
                        const int b = b0 + bi;
                        uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                        uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                        float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                        float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                        int8 wb0 = UNPACK_Q4_I8(pk0);
                        int8 wb1 = UNPACK_Q4_I8(pk1);
                        SLM64_I8_PAIR(bi, 0, 1, s00, s10, s01, s11);
                        SLM64_I8_PAIR(bi, 2, 3, s02, s12, s03, s13);
                        SLM64_I8_PAIR(bi, 4, 5, s04, s14, s05, s15);
                        SLM64_I8_PAIR(bi, 6, 7, s06, s16, s07, s17);
                    }
                } else {
                    for (int bi = 0; bi < bk; bi++) {
                        const int b = b0 + bi;
                        uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                        uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                        float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                        float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                        int8 wb0 = UNPACK_Q4_I8(pk0);
                        int8 wb1 = UNPACK_Q4_I8(pk1);
                        if (nt_tiles >= 2) SLM64_I8_PAIR(bi, 0, 1, s00, s10, s01, s11);
                        else {
                            int8 _q0 = as_int8(vload8(0, &slm_q[bi][lane << 3]));
                            float8 _da0 = vload8(0, &slm_d[bi][0]);
                            s00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb0, (int8)0)), _da0 * ws0, s00);
                            s10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb1, (int8)0)), _da0 * ws1, s10);
                        }
                        for (int t = 2; t < nt_tiles; t++) {
                            int8 _qt = as_int8(vload8(0, &slm_q[bi][(t << 6) | (lane << 3)]));
                            float8 _dat = vload8(0, &slm_d[bi][t * 8]);
                            if (t == 2) {
                                s02 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb0, (int8)0)), _dat * ws0, s02);
                                s12 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb1, (int8)0)), _dat * ws1, s12);
                            } else if (t == 3) {
                                s03 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb0, (int8)0)), _dat * ws0, s03);
                                s13 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb1, (int8)0)), _dat * ws1, s13);
                            } else if (t == 4) {
                                s04 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb0, (int8)0)), _dat * ws0, s04);
                                s14 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb1, (int8)0)), _dat * ws1, s14);
                            } else if (t == 5) {
                                s05 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb0, (int8)0)), _dat * ws0, s05);
                                s15 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb1, (int8)0)), _dat * ws1, s15);
                            } else if (t == 6) {
                                s06 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb0, (int8)0)), _dat * ws0, s06);
                                s16 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb1, (int8)0)), _dat * ws1, s16);
                            } else if (t == 7) {
                                s07 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb0, (int8)0)), _dat * ws0, s07);
                                s17 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_qt, wb1, (int8)0)), _dat * ws1, s17);
                            }
                        }
                    }
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 wb0 = UNPACK_Q4_I8(pk0);
                    SLM64_I8_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) SLM64_I8_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) SLM64_I8_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) SLM64_I8_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) SLM64_I8_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) SLM64_I8_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) SLM64_I8_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) SLM64_I8_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef SLM64_I8_PAIR
#undef SLM64_I8_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8( 0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8( 8, s01, s11);
    if (nt_tiles > 2) WRITE_TILE8(16, s02, s12);
    if (nt_tiles > 3) WRITE_TILE8(24, s03, s13);
    if (nt_tiles > 4) WRITE_TILE8(32, s04, s14);
    if (nt_tiles > 5) WRITE_TILE8(40, s05, s15);
    if (nt_tiles > 6) WRITE_TILE8(48, s06, s16);
    if (nt_tiles > 7) WRITE_TILE8(56, s07, s17);
}

/* =========================================================================
 * Full-Pipeline Level Zero Elementwise & Activation Kernels
 * ========================================================================= */
typedef struct __attribute__((packed)) {
    float d;
    short sigma;
    char  qs[32];
} gpu_block_q8;

static inline float reduce_wg_sum64(float v, int sg_id, int lane, __local float *slm_sum) {
    float sg_s = sub_group_reduce_add(v);
    if (lane == 0) slm_sum[sg_id] = sg_s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = tot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return slm_sum[0];
}

static inline void store_q8_block4(float4 v, int lane, __global uchar *out_bytes) {
    float lmax = fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3)));
    float d    = sub_group_reduce_max(lmax) / 127.0f;
    float id   = d != 0.0f ? (1.0f / d) : 0.0f;
    char4 cq   = convert_char4_rte(v * id);
    int psum   = (int)cq.s0 + (int)cq.s1 + (int)cq.s2 + (int)cq.s3;
    int sig    = sub_group_reduce_add(psum);
    vstore2(as_short2(as_uint(cq)), lane, (__global short *)(out_bytes + 6));
    if (lane == 0) {
        *(__global float *)out_bytes        = d;
        *(__global short *)(out_bytes + 4)  = (short)sig;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void rmsnorm_quant(
    __global const float *x, int ldx,
    __global const float *w,
    __global uchar *qa_bytes, int qstride_bytes,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    __global const float *xt = x + (size_t)tok * ldx;

    float sum = 0.0f;
    for (int i = lid * 4; i < E; i += 256) {
        float4 v = vload4(0, xt + i);
        sum += dot(v, v);
    }
    float inv_rms = rsqrt(reduce_wg_sum64(sum, sg_id, lane, slm_sum) / (float)E + eps);

    const int nb = E >> 5;
    __global uchar *qbase = qa_bytes + (size_t)tok * qstride_bytes;
    for (int b = sg_id; b < nb; b += 8) {
        int i = (b << 5) + lane * 4;
        float4 v = vload4(0, xt + i) * inv_rms * vload4(0, w + i);
        store_q8_block4(v, lane, qbase + (size_t)b * 40);
    }
}

inline float8 act_mul8(float8 g, float8 u, int act_type) {
    if (act_type == 1) {
        float8 neg2z = -1.5957691216f * g * fma((float8)(0.044715f), g * g, (float8)(1.0f));
        return g * native_recip(1.0f + native_exp(neg2z)) * u;
    }
    return g * native_recip(1.0f + native_exp(-g)) * u;
}

inline float4 act_mul4(float4 g, float4 u, int act_type) {
    if (act_type == 1) {
        float4 neg2z = -1.5957691216f * g * fma((float4)(0.044715f), g * g, (float4)(1.0f));
        return g * native_recip(1.0f + native_exp(neg2z)) * u;
    }
    return g * native_recip(1.0f + native_exp(-g)) * u;
}

/* Fused Q4_0 gate + up + activation kernel for gpu_pipe (n_tok >= 32):
 * local_size = 64 (8 subgroups), 64 output rows x 64 tokens per WG.
 * Each subgroup computes both gate and up for 1 row-tile (8 rows) x 8 token-tiles (64 tokens),
 * sharing SLM qa loads across both matrices and writing a single activated FP32 buffer. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_gate_up_act_slm64(
    __global const uchar *wqs_gate, __global const half *wd_gate,
    __global const uchar *wqs_up,   __global const half *wd_up,
    __global const uchar * restrict qa_bytes,
    __global float * restrict y,
    int ldy, int qstride_bytes, int n_tok, int nb, int FF, int act_type)
{
    __local uint  slm_q[8][512];
    __local float slm_d[8][64];

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */
    const int g0    = (int)get_group_id(1) * 8 + sg_id;
    const int tb    = (int)get_group_id(0) * 64;
    const int valid_g0 = (g0 * 8 < FF);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wpg = (__global const uint *)(wqs_gate + (size_t)g0 * nb * 128);
    __global const half *dpg = wd_gate + (size_t)g0 * nb * 8;
    __global const uint *wpu = (__global const uint *)(wqs_up   + (size_t)g0 * nb * 128);
    __global const half *dpu = wd_up   + (size_t)g0 * nb * 8;

    float8 sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f, sg4 = 0.0f, sg5 = 0.0f, sg6 = 0.0f, sg7 = 0.0f;
    float8 su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f, su4 = 0.0f, su5 = 0.0f, su6 = 0.0f, su7 = 0.0f;

#define GU_PAIR(bi_idx, tA, tB, ag0, au0, ag1, au1) do { \
    int8 _q0   = as_int8(vload8(0, &slm_q[(bi_idx)][((tA) << 6) | (lane << 3)])); \
    int8 _q1   = as_int8(vload8(0, &slm_q[(bi_idx)][((tB) << 6) | (lane << 3)])); \
    int8 _dg0  = intel_sub_group_i8_i8_matrix_mad_k32(_q0, wbg, (int8)0); \
    int8 _du0  = intel_sub_group_i8_i8_matrix_mad_k32(_q0, wbu, (int8)0); \
    int8 _dg1  = intel_sub_group_i8_i8_matrix_mad_k32(_q1, wbg, (int8)0); \
    int8 _du1  = intel_sub_group_i8_i8_matrix_mad_k32(_q1, wbu, (int8)0); \
    float8 _da0 = vload8(0, &slm_d[(bi_idx)][(tA) * 8]); \
    float8 _da1 = vload8(0, &slm_d[(bi_idx)][(tB) * 8]); \
    (ag0) = fma(convert_float8(_dg0), _da0 * wsg, (ag0)); \
    (au0) = fma(convert_float8(_du0), _da0 * wsu, (au0)); \
    (ag1) = fma(convert_float8(_dg1), _da1 * wsg, (ag1)); \
    (au1) = fma(convert_float8(_du1), _da1 * wsu, (au1)); \
} while (0)

#define GU_STEP(bi_idx, t_idx, ag, au) do { \
    int8 _q   = as_int8(vload8(0, &slm_q[(bi_idx)][((t_idx) << 6) | (lane << 3)])); \
    float8 _da = vload8(0, &slm_d[(bi_idx)][(t_idx) * 8]); \
    int8 _dg = intel_sub_group_i8_i8_matrix_mad_k32(_q, wbg, (int8)0); \
    int8 _du = intel_sub_group_i8_i8_matrix_mad_k32(_q, wbu, (int8)0); \
    (ag) = fma(convert_float8(_dg), _da * wsg, (ag)); \
    (au) = fma(convert_float8(_du), _da * wsu, (au)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        for (int idx = lid; idx < 512; idx += 64) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | tm;
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti] = *(__global const float *)ab;
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                slm_q[bi][qoff +  0] = qu.s0; slm_q[bi][qoff +  8] = qu.s1;
                slm_q[bi][qoff + 16] = qu.s2; slm_q[bi][qoff + 24] = qu.s3;
                slm_q[bi][qoff + 32] = qu.s4; slm_q[bi][qoff + 40] = qu.s5;
                slm_q[bi][qoff + 48] = qu.s6; slm_q[bi][qoff + 56] = qu.s7;
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f;
                for (int lk = 0; lk < 8; lk++) slm_q[bi][qoff + (lk << 3)] = 0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (nt_tiles == 8) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pkg = intel_sub_group_block_read4(wpg + (size_t)b * 32);
                    uint4 pku = intel_sub_group_block_read4(wpu + (size_t)b * 32);
                    float wsg = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpg + (size_t)b * 8)));
                    float wsu = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpu + (size_t)b * 8)));
                    int8 wbg = UNPACK_Q4_I8(pkg);
                    int8 wbu = UNPACK_Q4_I8(pku);
                    GU_PAIR(bi, 0, 1, sg0, su0, sg1, su1);
                    GU_PAIR(bi, 2, 3, sg2, su2, sg3, su3);
                    GU_PAIR(bi, 4, 5, sg4, su4, sg5, su5);
                    GU_PAIR(bi, 6, 7, sg6, su6, sg7, su7);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pkg = intel_sub_group_block_read4(wpg + (size_t)b * 32);
                    uint4 pku = intel_sub_group_block_read4(wpu + (size_t)b * 32);
                    float wsg = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpg + (size_t)b * 8)));
                    float wsu = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpu + (size_t)b * 8)));
                    int8 wbg = UNPACK_Q4_I8(pkg);
                    int8 wbu = UNPACK_Q4_I8(pku);
                    if (nt_tiles >= 2) GU_PAIR(bi, 0, 1, sg0, su0, sg1, su1);
                    else               GU_STEP(bi, 0, sg0, su0);
                    if (nt_tiles > 2) GU_STEP(bi, 2, sg2, su2);
                    if (nt_tiles > 3) GU_STEP(bi, 3, sg3, su3);
                    if (nt_tiles > 4) GU_STEP(bi, 4, sg4, su4);
                    if (nt_tiles > 5) GU_STEP(bi, 5, sg5, su5);
                    if (nt_tiles > 6) GU_STEP(bi, 6, sg6, su6);
                    if (nt_tiles > 7) GU_STEP(bi, 7, sg7, su7);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef GU_PAIR
#undef GU_STEP
#undef UNPACK_Q4_I8
    if (!valid_g0) return;
    const int row = g0 * 8 + lane;
    if (row >= FF) return;

#define WRITE_GU_TILE8(t_base, vg, vu) do { \
    float8 _act = act_mul8((vg), (vu), act_type); \
    float a0[8] = { _act.s0, _act.s1, _act.s2, _act.s3, _act.s4, _act.s5, _act.s6, _act.s7 }; \
    for (int m = 0; m < 8 && (t_base) + m < nbt; m++) \
        y[(size_t)(tb + (t_base) + m) * ldy + row] = a0[m]; \
} while (0)

    WRITE_GU_TILE8( 0, sg0, su0);
    if (nt_tiles > 1) WRITE_GU_TILE8( 8, sg1, su1);
    if (nt_tiles > 2) WRITE_GU_TILE8(16, sg2, su2);
    if (nt_tiles > 3) WRITE_GU_TILE8(24, sg3, su3);
    if (nt_tiles > 4) WRITE_GU_TILE8(32, sg4, su4);
    if (nt_tiles > 5) WRITE_GU_TILE8(40, sg5, su5);
    if (nt_tiles > 6) WRITE_GU_TILE8(48, sg6, su6);
    if (nt_tiles > 7) WRITE_GU_TILE8(56, sg7, su7);
#undef WRITE_GU_TILE8
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void silu_mul_quant(
    __global const float *gate, int ld_gate,
    __global const float *up,   int ld_up,
    __global uchar *qa_bytes,   int qstride_bytes,
    int n_tok, int FF, int act_type)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    __global const float *gt = gate + (size_t)tok * ld_gate;
    __global const float *ut = up   + (size_t)tok * ld_up;
    __global uchar *qbase    = qa_bytes + (size_t)tok * qstride_bytes;

    const int nb = FF >> 5;
    for (int b = sg_id; b < nb; b += 8) {
        int i = (b << 5) + lane * 4;
        float4 v = act_mul4(vload4(0, gt + i), vload4(0, ut + i), act_type);
        store_q8_block4(v, lane, qbase + (size_t)b * 40);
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

/* Fused Q/K per-head RMSNorm, Rotary Position Embedding (RoPE), and FP16 KV-Cache Store.
 * 8 subgroups in parallel across heads; hardware sub_group_reduce_add with 0 SLM barriers. */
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
            inv_rms = rsqrt(sub_group_reduce_add(sum) * inv_d + eps);
        }
        if (rd == D) {
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                int i1 = i0 + h2;
                float8 a  = (float)p * vload8(0, ifreq + i0);
                float8 cs = native_cos(a);
                float8 sn = native_sin(a);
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
                    float8 cs = native_cos(a);
                    float8 sn = native_sin(a);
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
            inv_rms = rsqrt(sub_group_reduce_add(sum) * inv_d + eps);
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
            inv_v_rms = rsqrt(sub_group_reduce_add(vsum) * inv_d + eps);
        }
        const size_t off = ((size_t)slot * KV + kvh) * D;
        if (rd == D) {
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                int i1 = i0 + h2;
                float8 a  = (float)p * vload8(0, ifreq + i0);
                float8 cs = native_cos(a);
                float8 sn = native_sin(a);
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
                    float8 cs = native_cos(a);
                    float8 sn = native_sin(a);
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
    const int tok_row = lid;
    const int m_idx = wg_m + tok_row;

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

        const int tok_base = m_half * 32;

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

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void rmsnorm_to_f16(
    __global const float *x, int ldx,
    __global const float *w,
    __global half *dst, int ld_dst,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    __global const float *xt = x + (size_t)tok * ldx;
    __global half *dt        = dst + (size_t)tok * ld_dst;

    float sum = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        sum = fma(v.s0, v.s0, sum); sum = fma(v.s1, v.s1, sum);
        sum = fma(v.s2, v.s2, sum); sum = fma(v.s3, v.s3, sum);
        sum = fma(v.s4, v.s4, sum); sum = fma(v.s5, v.s5, sum);
        sum = fma(v.s6, v.s6, sum); sum = fma(v.s7, v.s7, sum);
    }
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_sum[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float s = slm_sum[lane];
        float total = sub_group_reduce_add(s);
        if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_rms = slm_sum[0];
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        float8 wv = vload8(0, w + i);
        float8 norm = v * inv_rms * wv;
        vstore8(convert_half8(norm), 0, dt + i);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void fused_add_rmsnorm_f16(
    __global float *x, int ldx,
    __global const float *res, int ld_res,
    __global const float *post_w,
    __global const float *next_w,
    __global half *dst, int ld_dst,
    int n_tok, int E, float eps, float out_scale)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */

    __global float *xt        = x   + (size_t)tok * ldx;
    __global const float *rt  = res + (size_t)tok * ld_res;
    __global half *dt         = dst + (size_t)tok * ld_dst;

    float inv_rms_res = 1.0f;
    if (post_w) {
        float sum_res = 0.0f;
        for (int i = lid * 8; i < E; i += 512) {
            float8 r = vload8(0, rt + i);
            sum_res = fma(r.s0, r.s0, sum_res); sum_res = fma(r.s1, r.s1, sum_res);
            sum_res = fma(r.s2, r.s2, sum_res); sum_res = fma(r.s3, r.s3, sum_res);
            sum_res = fma(r.s4, r.s4, sum_res); sum_res = fma(r.s5, r.s5, sum_res);
            sum_res = fma(r.s6, r.s6, sum_res); sum_res = fma(r.s7, r.s7, sum_res);
        }
        float sg_res = sub_group_reduce_add(sum_res);
        if (lane == 0) slm_sum[sg_id] = sg_res;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg_id == 0) {
            float s = slm_sum[lane];
            float total = sub_group_reduce_add(s);
            if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        inv_rms_res = slm_sum[0];
    }

    float sum_x = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        float8 r = vload8(0, rt + i);
        float8 new_v = post_w ? ((v + (r * inv_rms_res) * vload8(0, post_w + i)) * out_scale)
                              : ((v + r) * out_scale);
        vstore8(new_v, 0, xt + i);

        sum_x = fma(new_v.s0, new_v.s0, sum_x); sum_x = fma(new_v.s1, new_v.s1, sum_x);
        sum_x = fma(new_v.s2, new_v.s2, sum_x); sum_x = fma(new_v.s3, new_v.s3, sum_x);
        sum_x = fma(new_v.s4, new_v.s4, sum_x); sum_x = fma(new_v.s5, new_v.s5, sum_x);
        sum_x = fma(new_v.s6, new_v.s6, sum_x); sum_x = fma(new_v.s7, new_v.s7, sum_x);
    }
    float sg_x = sub_group_reduce_add(sum_x);
    if (lane == 0) slm_sum[sg_id] = sg_x;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float s = slm_sum[lane];
        float total = sub_group_reduce_add(s);
        if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_rms_x = slm_sum[0];

    for (int i = lid * 8; i < E; i += 512) {
        float8 new_v = vload8(0, xt + i);
        float8 nw = vload8(0, next_w + i);
        float8 norm = new_v * inv_rms_x * nw;
        vstore8(convert_half8(norm), 0, dt + i);
    }
}

__kernel void silu_mul_to_f16(
    __global const float *gate, int ld_gate,
    __global const float *up,   int ld_up,
    __global half *dst,         int ld_dst,
    int n_tok, int FF, int act_type)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    const int lid = (int)get_local_id(0);
    __global const float *gt = gate + (size_t)tok * ld_gate;
    __global const float *ut = up   + (size_t)tok * ld_up;
    __global half *dt        = dst  + (size_t)tok * ld_dst;

    for (int i = lid * 8; i < FF; i += 512) {
        float8 g = vload8(0, gt + i);
        float8 u = vload8(0, ut + i);
        vstore8(convert_half8(act_mul8(g, u, act_type)), 0, dt + i);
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
    __local half k_slm[2][16][128];
    __local uint v_slm[2][8][128];
    __local uint slm_q[8][8][64];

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

    int8 q_reg[8];
    #pragma unroll
    for (int s = 0; s < 8; s++) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            ((uint *)&q_reg[s])[r] = slm_q[sg_id][r][s * 8 + lane];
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

    int buf = 0;
    {
        int ki0 = sg_id * 2;
        int ki1 = ki0 + 1;
        int k_idx0 = k_wg_start + ki0;
        int k_idx1 = k_wg_start + ki1;
        half8 v0a = (half8)0, v0b = (half8)0, v1a = (half8)0, v1b = (half8)0;
        if (k_idx0 < k_wg_end) {
            int slot0 = win > 0 ? (k_idx0 % cap_a) : k_idx0;
            size_t kv_off0 = ((size_t)slot0 * KV + kvh) * D;
            vstore8(vload8(0, kc + kv_off0 + lane * 8), 0, &k_slm[0][ki0][lane * 8]);
            vstore8(vload8(0, kc + kv_off0 + lane * 8 + 64), 0, &k_slm[0][ki0][lane * 8 + 64]);
            v0a = vload8(0, vc + kv_off0 + lane * 8);
            v0b = vload8(0, vc + kv_off0 + lane * 8 + 64);
        }
        if (k_idx1 < k_wg_end) {
            int slot1 = win > 0 ? (k_idx1 % cap_a) : k_idx1;
            size_t kv_off1 = ((size_t)slot1 * KV + kvh) * D;
            vstore8(vload8(0, kc + kv_off1 + lane * 8), 0, &k_slm[0][ki1][lane * 8]);
            vstore8(vload8(0, kc + kv_off1 + lane * 8 + 64), 0, &k_slm[0][ki1][lane * 8 + 64]);
            v1a = vload8(0, vc + kv_off1 + lane * 8);
            v1b = vload8(0, vc + kv_off1 + lane * 8 + 64);
        }
        uint8 pka, pkb;
        pka.s0 = as_uint((half2)(v0a.s0, v1a.s0)); pka.s1 = as_uint((half2)(v0a.s1, v1a.s1));
        pka.s2 = as_uint((half2)(v0a.s2, v1a.s2)); pka.s3 = as_uint((half2)(v0a.s3, v1a.s3));
        pka.s4 = as_uint((half2)(v0a.s4, v1a.s4)); pka.s5 = as_uint((half2)(v0a.s5, v1a.s5));
        pka.s6 = as_uint((half2)(v0a.s6, v1a.s6)); pka.s7 = as_uint((half2)(v0a.s7, v1a.s7));
        pkb.s0 = as_uint((half2)(v0b.s0, v1b.s0)); pkb.s1 = as_uint((half2)(v0b.s1, v1b.s1));
        pkb.s2 = as_uint((half2)(v0b.s2, v1b.s2)); pkb.s3 = as_uint((half2)(v0b.s3, v1b.s3));
        pkb.s4 = as_uint((half2)(v0b.s4, v1b.s4)); pkb.s5 = as_uint((half2)(v0b.s5, v1b.s5));
        pkb.s6 = as_uint((half2)(v0b.s6, v1b.s6)); pkb.s7 = as_uint((half2)(v0b.s7, v1b.s7));
        vstore8(pka, 0, &v_slm[0][sg_id][lane * 8]);
        vstore8(pkb, 0, &v_slm[0][sg_id][lane * 8 + 64]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        int next_base = k_base + 16;
        int next_buf  = buf ^ 1;
        if (next_base < k_wg_end) {
            int ki0 = sg_id * 2;
            int ki1 = ki0 + 1;
            int k_idx0 = next_base + ki0;
            int k_idx1 = next_base + ki1;
            half8 v0a = (half8)0, v0b = (half8)0, v1a = (half8)0, v1b = (half8)0;
            if (k_idx0 < k_wg_end) {
                int slot0 = win > 0 ? (k_idx0 % cap_a) : k_idx0;
                size_t kv_off0 = ((size_t)slot0 * KV + kvh) * D;
                vstore8(vload8(0, kc + kv_off0 + lane * 8), 0, &k_slm[next_buf][ki0][lane * 8]);
                vstore8(vload8(0, kc + kv_off0 + lane * 8 + 64), 0, &k_slm[next_buf][ki0][lane * 8 + 64]);
                v0a = vload8(0, vc + kv_off0 + lane * 8);
                v0b = vload8(0, vc + kv_off0 + lane * 8 + 64);
            }
            if (k_idx1 < k_wg_end) {
                int slot1 = win > 0 ? (k_idx1 % cap_a) : k_idx1;
                size_t kv_off1 = ((size_t)slot1 * KV + kvh) * D;
                vstore8(vload8(0, kc + kv_off1 + lane * 8), 0, &k_slm[next_buf][ki1][lane * 8]);
                vstore8(vload8(0, kc + kv_off1 + lane * 8 + 64), 0, &k_slm[next_buf][ki1][lane * 8 + 64]);
                v1a = vload8(0, vc + kv_off1 + lane * 8);
                v1b = vload8(0, vc + kv_off1 + lane * 8 + 64);
            }
            uint8 pka, pkb;
            pka.s0 = as_uint((half2)(v0a.s0, v1a.s0)); pka.s1 = as_uint((half2)(v0a.s1, v1a.s1));
            pka.s2 = as_uint((half2)(v0a.s2, v1a.s2)); pka.s3 = as_uint((half2)(v0a.s3, v1a.s3));
            pka.s4 = as_uint((half2)(v0a.s4, v1a.s4)); pka.s5 = as_uint((half2)(v0a.s5, v1a.s5));
            pka.s6 = as_uint((half2)(v0a.s6, v1a.s6)); pka.s7 = as_uint((half2)(v0a.s7, v1a.s7));
            pkb.s0 = as_uint((half2)(v0b.s0, v1b.s0)); pkb.s1 = as_uint((half2)(v0b.s1, v1b.s1));
            pkb.s2 = as_uint((half2)(v0b.s2, v1b.s2)); pkb.s3 = as_uint((half2)(v0b.s3, v1b.s3));
            pkb.s4 = as_uint((half2)(v0b.s4, v1b.s4)); pkb.s5 = as_uint((half2)(v0b.s5, v1b.s5));
            pkb.s6 = as_uint((half2)(v0b.s6, v1b.s6)); pkb.s7 = as_uint((half2)(v0b.s7, v1b.s7));
            vstore8(pka, 0, &v_slm[next_buf][sg_id][lane * 8]);
            vstore8(pkb, 0, &v_slm[next_buf][sg_id][lane * 8 + 64]);
        }

        float8 acc0 = 0.0f;
        float8 acc1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int8 b_val0 = as_int8(vload8(0, (__local const uint *)&k_slm[buf][lane + 0][s * 16]));
            int8 b_val1 = as_int8(vload8(0, (__local const uint *)&k_slm[buf][lane + 8][s * 16]));
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[s], b_val0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[s], b_val1, acc1);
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
            int8 b_val;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                ((uint *)&b_val)[j] = v_slm[buf][j][d_blk * 8 + lane];
            }
            out_acc[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, b_val, out_acc[d_blk]);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
        buf = next_buf;
    }

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            float inv_l = l_curr[r] > 0.0f ? native_recip(l_curr[r]) : 0.0f;
            float sc_base = (gate && ld_gate == H) ? (inv_l * native_recip(1.0f + native_exp(-gate[(size_t)t * ld_gate + h]))) : inv_l;
            int elem_gate = (gate && ld_gate > H);
            __global const float *gptr = elem_gate ? (gate + (size_t)t * ld_gate + (size_t)h * 2 * D + D) : 0;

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

/* Compute GDN decay = exp(softplus(alpha_w * ha + ssm_dt) * ssm_a) and beta = sigmoid(beta_w * ha).
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: (H_v, n_tok, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_prep_alpha_beta(
    __global const half * restrict ha, int ld_ha,
    __global const float * restrict alpha_w,
    __global const float * restrict beta_w,
    __global const float * restrict ssm_dt,
    __global const float * restrict ssm_a,
    __global float * restrict decay_out,
    __global float * restrict beta_out,
    int n_tok, int E, int H_v)
{
    __local float sa[8], sb[8];
    const int hv = (int)get_group_id(0);
    const int t  = (int)get_group_id(1);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid = sg * 8 + lane;
    if (hv >= H_v || t >= n_tok) return;

    __global const half  *xt = ha + (size_t)t * ld_ha;
    __global const float *aw = alpha_w + (size_t)hv * E;
    __global const float *bw = beta_w  + (size_t)hv * E;
    float acc_a = 0.0f, acc_b = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 xv = convert_float8(vload8(0, xt + i));
        float8 a8 = vload8(0, aw + i) * xv;
        float8 b8 = vload8(0, bw + i) * xv;
        acc_a += a8.s0 + a8.s1 + a8.s2 + a8.s3 + a8.s4 + a8.s5 + a8.s6 + a8.s7;
        acc_b += b8.s0 + b8.s1 + b8.s2 + b8.s3 + b8.s4 + b8.s5 + b8.s6 + b8.s7;
    }
    float sg_a = sub_group_reduce_add(acc_a);
    float sg_b = sub_group_reduce_add(acc_b);
    if (lane == 0) { sa[sg] = sg_a; sb[sg] = sg_b; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float ta = sub_group_reduce_add(sa[lane]);
        float tb = sub_group_reduce_add(sb[lane]);
        if (lane == 0) {
            float ab = ta + ssm_dt[hv];
            float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
            decay_out[(size_t)t * H_v + hv] = native_exp(sp * ssm_a[hv]);
            beta_out [(size_t)t * H_v + hv] = native_recip(1.0f + native_exp(-tb));
        }
    }
}

/* Compute GDN decay and beta directly from Q8-quantized RMSNorm output qa_bytes.
 * Tile: 8 tokens x 4 heads per WG so qa loads are shared 4-ways via SLM and weights are coalesced.
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: ((n_tok + 7) / 8, (H_v + 3) / 4, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_prep_alpha_beta_q8(
    __global const uchar * restrict qa_bytes, int qstride_bytes,
    __global const float * restrict alpha_w,
    __global const float * restrict beta_w,
    __global const float * restrict ssm_dt,
    __global const float * restrict ssm_a,
    __global float * restrict decay_out,
    __global float * restrict beta_out,
    int n_tok, int E, int H_v)
{
    __local half  xs[8][256];
    __local float sa[8][8], sb[8][8];
    const int tb = (int)get_group_id(0) * 8;
    const int hb = (int)get_group_id(1) * 4;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid = sg * 8 + lane;
    if (tb >= n_tok || hb >= H_v) return;

    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;
    const int nh  = H_v - hb < 4 ? H_v - hb : 4;
    const int nb  = E >> 5;

    float acc_a[4][8], acc_b[4][8];
    for (int h = 0; h < 4; h++)
        for (int k = 0; k < 8; k++) { acc_a[h][k] = 0.0f; acc_b[h][k] = 0.0f; }

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        /* Cooperatively dequantize up to nbt x bk blocks into xs[8][256] (8 WGs x 8 lanes = 8 blocks/step) */
        if (sg < bk) {
            for (int k = 0; k < nbt; k++) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + k) * qstride_bytes + (size_t)(b0 + sg) * 40;
                float da = *(__global const float *)ab;
                ushort2 pq = vload2(0, (__global const ushort *)(ab + 6 + lane * 4));
                char4 cq = as_char4(pq);
                half4 hv4 = convert_half4(convert_float4(cq) * da);
                vstore4(hv4, 0, &xs[k][sg * 32 + lane * 4]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < bk) {
            const int elem = b0 * 32 + lid * 4;
            for (int h = 0; h < nh; h++) {
                const int hv = hb + h;
                float4 aw4 = vload4(0, alpha_w + (size_t)hv * E + elem);
                float4 bw4 = vload4(0, beta_w  + (size_t)hv * E + elem);
                for (int k = 0; k < nbt; k++) {
                    float4 xv = convert_float4(vload4(0, &xs[k][lid * 4]));
                    acc_a[h][k] += dot(aw4, xv);
                    acc_b[h][k] += dot(bw4, xv);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int h = 0; h < nh; h++) {
        const int hv = hb + h;
        for (int k = 0; k < nbt; k++) {
            float sg_a = sub_group_reduce_add(acc_a[h][k]);
            float sg_b = sub_group_reduce_add(acc_b[h][k]);
            if (lane == 0) { sa[k][sg] = sg_a; sb[k][sg] = sg_b; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            for (int k = 0; k < nbt; k++) {
                float ta = sub_group_reduce_add(sa[k][lane]);
                float tb_s = sub_group_reduce_add(sb[k][lane]);
                if (lane == 0) {
                    float ab = ta + ssm_dt[hv];
                    float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
                    decay_out[(size_t)(tb + k) * H_v + hv] = native_exp(sp * ssm_a[hv]);
                    beta_out [(size_t)(tb + k) * H_v + hv] = native_recip(1.0f + native_exp(-tb_s));
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/* Depthwise causal conv1d + SiLU on qkv_raw [n_tok, C] in-place, updating conv_state [(K-1)*C].
 * Group: (64, 1, 1). Grid: ((C + 63)/64, 1, 1). */
__kernel void gdn_conv_silu(
    __global float * restrict qkv, int ld_qkv,
    __global float * restrict conv_state,
    __global const float * restrict conv_wt,
    int n_tok, int C, int K)
{
    const int ch = (int)get_global_id(0);
    if (ch >= C) return;

    float h[8], w[8];
    for (int k = 0; k < K; k++) w[k] = conv_wt[(size_t)k * C + ch];
    for (int k = 0; k < K - 1; k++) h[k] = conv_state[(size_t)k * C + ch];

    for (int t = 0; t < n_tok; t++) {
        float cur = qkv[(size_t)t * ld_qkv + ch];
        float acc = 0.0f;
        for (int k = 0; k < K - 1; k++) acc = fma(h[k], w[k], acc);
        acc = fma(cur, w[K - 1], acc);
        qkv[(size_t)t * ld_qkv + ch] = acc * native_recip(1.0f + native_exp(-acc));
        for (int k = 0; k < K - 2; k++) h[k] = h[k + 1];
        if (K >= 2) h[K - 2] = cur;
    }
    for (int k = 0; k < K - 1; k++) conv_state[(size_t)k * C + ch] = h[k];
}

/* L2 normalize Q and K heads in-place, scaling Q by q_scale (1/sqrt(S)).
 * qkv layout per token: [Q: H_k*S | K: H_k*S | V: H_v*S].
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: ((n_tok * 2 * H_k + 7)/8, 1, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_l2_norm_qk(
    __global float * restrict qkv, int ld_qkv,
    int n_tok, int H_k, int S, float eps, float q_scale)
{
    const int idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    const int total = n_tok * 2 * H_k;
    if (idx >= total) return;
    const int lane = get_sub_group_local_id();
    const int t = idx / (2 * H_k);
    const int hk2 = idx - t * (2 * H_k);
    const int is_q = hk2 < H_k;
    __global float *vec = qkv + (size_t)t * ld_qkv + (size_t)hk2 * S;

    float sum = 0.0f;
    for (int i = lane * 8; i < S; i += 64) {
        float8 v = vload8(0, vec + i);
        v *= v;
        sum += v.s0 + v.s1 + v.s2 + v.s3 + v.s4 + v.s5 + v.s6 + v.s7;
    }
    float inv = rsqrt(sub_group_reduce_add(sum) + eps) * (is_q ? q_scale : 1.0f);
    for (int i = lane * 8; i < S; i += 64)
        vstore8(vload8(0, vec + i) * inv, 0, vec + i);
}

/* Register-resident Gated DeltaNet state recurrence.
 * State M: [H_v, S, S] floats (row j has S cols; lane l owns cols l, l+8, ..., l+(nc-1)*8).
 * q_in already scaled by q_scale. Grid: (H_v * ((S + 7) / 8), 1, 1), Group: (64, 1, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_recurrence(
    __global const float * restrict q_in, int ld_q,
    __global const float * restrict k_in, int ld_k,
    __global const float * restrict v_in, int ld_v,
    __global const float * restrict decay,
    __global const float * restrict beta,
    __global float * restrict state,
    __global float * restrict out, int ld_out,
    int n_tok, int H_k, int H_v, int S)
{
    __local float k_slm[256];
    __local float q_slm[256];

    const int n_rb = (S + 7) >> 3;
    const int wg   = (int)get_group_id(0);
    const int hv   = wg / n_rb;
    const int j    = (wg - hv * n_rb) * 8 + get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid  = get_sub_group_id() * 8 + lane;
    if (hv >= H_v) return;

    const int hk = hv % H_k;
    const int nc = S >> 3; /* <= 16 for S <= 128 */
    const int valid_row = (j < S);
    __global float *s_ptr = state + ((size_t)hv * S + (valid_row ? j : 0)) * S;

    float m[16];
    if (valid_row) {
        for (int c = 0; c < nc; c++) m[c] = s_ptr[c * 8 + lane];
    }

    for (int t = 0; t < n_tok; t++) {
        __global const float *kt = k_in + (size_t)t * ld_k + (size_t)hk * S;
        __global const float *qt = q_in + (size_t)t * ld_q + (size_t)hk * S;
        for (int i = lid; i < S; i += 64) {
            k_slm[i] = kt[i];
            q_slm[i] = qt[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (valid_row) {
            const float dec = decay[(size_t)t * H_v + hv];
            const float bet = beta [(size_t)t * H_v + hv];
            const float vj  = v_in[(size_t)t * ld_v + (size_t)hv * S + j];

            float mk = 0.0f;
            for (int c = 0; c < nc; c++) mk = fma(m[c], k_slm[c * 8 + lane], mk);
            mk = sub_group_reduce_add(mk);

            float dj = (vj - dec * mk) * bet;
            float oq = 0.0f;
            for (int c = 0; c < nc; c++) {
                float kv = k_slm[c * 8 + lane];
                float r  = fma(dec, m[c], dj * kv);
                m[c] = r;
                oq = fma(r, q_slm[c * 8 + lane], oq);
            }
            oq = sub_group_reduce_add(oq);
            if (lane == 0) out[(size_t)t * ld_out + (size_t)hv * S + j] = oq;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (valid_row) {
        for (int c = 0; c < nc; c++) s_ptr[c * 8 + lane] = m[c];
    }
}

/* Gated per-head RMSNorm: dst = rmsnorm(o, ssm_norm, eps) * silu(z).
 * Writes FP16 to ha (if non-NULL) and/or FP32 to out_f32 (if non-NULL).
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: ((n_tok * H_v + 7)/8, 1, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_norm_gate(
    __global const float * restrict o, int ld_o,
    __global const float * restrict z, int ld_z,
    __global const float * restrict nw,
    __global half * restrict ha, int ld_ha,
    __global float * restrict out_f32, int ld_f32,
    int n_tok, int H_v, int S, float eps)
{
    const int idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    if (idx >= n_tok * H_v) return;
    const int lane = get_sub_group_local_id();
    const int t  = idx / H_v;
    const int hv = idx - t * H_v;
    __global const float *op = o + (size_t)t * ld_o + (size_t)hv * S;
    __global const float *zp = z + (size_t)t * ld_z + (size_t)hv * S;

    float sum = 0.0f;
    for (int i = lane * 8; i < S; i += 64) {
        float8 v = vload8(0, op + i);
        v *= v;
        sum += v.s0 + v.s1 + v.s2 + v.s3 + v.s4 + v.s5 + v.s6 + v.s7;
    }
    float inv = rsqrt(sub_group_reduce_add(sum) / (float)S + eps);

    __global half  *hp = ha      ? (ha      + (size_t)t * ld_ha  + (size_t)hv * S) : 0;
    __global float *fp = out_f32 ? (out_f32 + (size_t)t * ld_f32 + (size_t)hv * S) : 0;
    for (int i = lane * 8; i < S; i += 64) {
        float8 ov = (vload8(0, op + i) * inv) * vload8(0, nw + i);
        float8 zv = vload8(0, zp + i);
        float8 res = ov * (zv * native_recip(1.0f + native_exp(-zv)));
        if (hp) vstore8(convert_half8(res), 0, hp + i);
        if (fp) vstore8(res, 0, fp + i);
    }
}

/* ============================================================================
 * High-Throughput SLM16 / SLM32 / SLM64 INT8 DPAS Kernels for Q4_1 / Q5_K / Q8_0
 * Matches gemm_q4_xmx_slm{16,32,64} (local_size=64, 128 rows x {16,32,64} tok/WG).
 * ============================================================================ */

#define SLMN_LOAD_Q4_1(b, wp, dp, wb, ws, wm) \
    uint4 pk_##wb = intel_sub_group_block_read4((wp) + (size_t)(b) * 32); \
    wb = (uint8)(pk_##wb & 0x0f0f0f0fu, (pk_##wb >> 4) & 0x0f0f0f0fu); \
    ws = (float)as_half(intel_sub_group_block_read_us((const __global ushort *)((dp) + (size_t)(b) * 16))); \
    wm = (float)as_half(intel_sub_group_block_read_us((const __global ushort *)((dp) + (size_t)(b) * 16 + 8)));

#define SLMN_LOAD_Q5_K(b, wp, dp, wb, ws, wm) \
    uint4 pk_##wb = intel_sub_group_block_read4((wp) + (size_t)(b) * 40); \
    uint  qh_##wb = intel_sub_group_block_read((wp) + (size_t)(b) * 40 + 32); \
    uint4 ml_##wb = (uint4)(qh_##wb & 0xFu, (qh_##wb >> 4) & 0xFu, (qh_##wb >> 8) & 0xFu, (qh_##wb >> 12) & 0xFu); \
    uint4 mh_##wb = (uint4)((qh_##wb >> 16) & 0xFu, (qh_##wb >> 20) & 0xFu, (qh_##wb >> 24) & 0xFu, (qh_##wb >> 28) & 0xFu); \
    wb = (uint8)((pk_##wb & 0x0f0f0f0fu) | ((ml_##wb * 0x02040810u) & 0x10101010u), \
                 ((pk_##wb >> 4) & 0x0f0f0f0fu) | ((mh_##wb * 0x02040810u) & 0x10101010u)); \
    const __global ushort *kdp_##wb = (const __global ushort *)(dp) + (size_t)((b) >> 3) * 80; \
    float dk_##wb  = (float)as_half(intel_sub_group_block_read_us(kdp_##wb)); \
    float dmk_##wb = (float)as_half(intel_sub_group_block_read_us(kdp_##wb + 8)); \
    ushort sc_##wb = intel_sub_group_block_read_us(kdp_##wb + 16 + ((b) & 7) * 8); \
    ws = dk_##wb * (float)(sc_##wb & 0xFFu); \
    wm = -(dmk_##wb * (float)(sc_##wb >> 8));

#define SLMN_LOAD_Q8_0(b, wp, dp, wb, ws, wm) \
    uint4 lo_##wb = intel_sub_group_block_read4((wp) + (size_t)(b) * 64); \
    uint4 hi_##wb = intel_sub_group_block_read4((wp) + (size_t)(b) * 64 + 32); \
    wb = as_int8((uint8)(lo_##wb, hi_##wb)); \
    ws = (float)as_half(intel_sub_group_block_read_us((const __global ushort *)((dp) + (size_t)(b) * 8))); \
    wm = 0.0f;

#define SLMN_ACC_DSIG(acc, qa, wb, ws, wm, da, bi, t) \
    (acc) = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32((qa), (wb), (int8)0)), (da) * (ws), fma(vload8(0, &slm_dsig[(bi)][(t) * 8]), (wm), (acc)))

#define SLMN_ACC_NODSIG(acc, qa, wb, ws, wm, da, bi, t) \
    (acc) = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32((qa), (wb), (int8)0)), (da) * (ws), (acc))

#define SLMN_STEP_TILE_BOTH(t, NT_TILES, s0x, s1x, ACC_MACRO) \
    if ((NT_TILES) > (t)) { \
        int8 qa_ = as_int8(vload8(0, &slm_q[bi][((t) << 6) | (lane << 3)])); \
        float8 da_ = vload8(0, &slm_d[bi][(t) * 8]); \
        ACC_MACRO(s0x, qa_, wb0, ws0, wm0, da_, bi, (t)); \
        ACC_MACRO(s1x, qa_, wb1, ws1, wm1, da_, bi, (t)); \
    }

#define SLMN_STEP_TILE_ONE(t, NT_TILES, s0x, ACC_MACRO) \
    if ((NT_TILES) > (t)) { \
        int8 qa_ = as_int8(vload8(0, &slm_q[bi][((t) << 6) | (lane << 3)])); \
        float8 da_ = vload8(0, &slm_d[bi][(t) * 8]); \
        ACC_MACRO(s0x, qa_, wb0, ws0, wm0, da_, bi, (t)); \
    }

#define DEFINE_Q_SLMN(SUFFIX, NT_TOK, NT_TILES, BK_STEP, IDX_LIM, WP_STRIDE, DP_STRIDE, LOAD_MACRO, ACC_MACRO, WB_TYPE, USE_DSIG) \
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void gemm_##SUFFIX##_xmx_slm##NT_TOK( \
    __global const uchar *wqs0, __global const half *wd0, __global float *y0, \
    __global const uchar *wqs1, __global const half *wd1, __global float *y1, \
    __global const uchar *wqs2, __global const half *wd2, __global float *y2, \
    __global const uchar *wqs3, __global const half *wd3, __global float *y3, \
    __global const uchar * restrict qa_bytes, \
    int4 wg_end, int4 out_rows4, int4 ldy4, \
    int nb, int qstride_bytes, int n_tok) \
{ \
    __local uint  slm_q[BK_STEP][(NT_TILES) * 64]; \
    __local float slm_d[BK_STEP][NT_TOK]; \
    __local float slm_dsig[(USE_DSIG) ? (BK_STEP) : 1][(USE_DSIG) ? (NT_TOK) : 1]; \
    SELECT_TASK((NT_TOK) == 64 ? (int)get_group_id(1) : (int)get_group_id(0)); \
    const int sg_id = get_sub_group_id(); \
    const int lane  = get_sub_group_local_id(); \
    const int lid   = sg_id * 8 + lane; \
    const int g0    = (local_wg * 8 + sg_id) * 2; \
    const int tb    = ((NT_TOK) == 64 ? (int)get_group_id(0) : (int)get_group_id(1)) * (NT_TOK); \
    const int valid_g0 = (g0 * 8 < out_rows); \
    const int valid_g1 = (g0 * 8 + 8 < out_rows); \
    const int nbt = n_tok - tb < (NT_TOK) ? n_tok - tb : (NT_TOK); \
    const int nt_tiles = (nbt + 7) >> 3; \
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * (WP_STRIDE)); \
    __global const uint *wp1 = wp0 + (WP_STRIDE) / 4; \
    __global const half *dp0 = wd + (size_t)g0 * (DP_STRIDE); \
    __global const half *dp1 = dp0 + (DP_STRIDE); \
    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f; \
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f; \
    for (int b0 = 0; b0 < nb; b0 += (BK_STEP)) { \
        const int bk = nb - b0 < (BK_STEP) ? nb - b0 : (BK_STEP); \
        for (int idx = lid; idx < (IDX_LIM); idx += 64) { \
            int bi = idx & ((BK_STEP) - 1); \
            int ti = idx >> ((BK_STEP) == 16 ? 4 : 3); \
            int tile = ti >> 3, tm = ti & 7; \
            int qoff = (tile << 6) | tm; \
            if (bi < bk && ti < nbt) { \
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40; \
                float da_v = *(__global const float *)ab; \
                slm_d[bi][ti] = da_v; \
                if (USE_DSIG) slm_dsig[bi][ti] = da_v * (float)(*(__global const short *)(ab + 4)); \
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6))); \
                slm_q[bi][qoff +  0] = qu.s0; slm_q[bi][qoff +  8] = qu.s1; \
                slm_q[bi][qoff + 16] = qu.s2; slm_q[bi][qoff + 24] = qu.s3; \
                slm_q[bi][qoff + 32] = qu.s4; slm_q[bi][qoff + 40] = qu.s5; \
                slm_q[bi][qoff + 48] = qu.s6; slm_q[bi][qoff + 56] = qu.s7; \
            } else if (bi < bk) { \
                slm_d[bi][ti] = 0.0f; \
                if (USE_DSIG) slm_dsig[bi][ti] = 0.0f; \
                for (int lk = 0; lk < 8; lk++) slm_q[bi][qoff + (lk << 3)] = 0; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (valid_g0) { \
            for (int bi = 0; bi < bk; bi++) { \
                const int b = b0 + bi; \
                WB_TYPE wb0; float ws0, wm0; \
                { LOAD_MACRO(b, wp0, dp0, wb0, ws0, wm0); } \
                if (valid_g1) { \
                    WB_TYPE wb1; float ws1, wm1; \
                    { LOAD_MACRO(b, wp1, dp1, wb1, ws1, wm1); } \
                    SLMN_STEP_TILE_BOTH(0, NT_TILES, s00, s10, ACC_MACRO) \
                    SLMN_STEP_TILE_BOTH(1, NT_TILES, s01, s11, ACC_MACRO) \
                    SLMN_STEP_TILE_BOTH(2, NT_TILES, s02, s12, ACC_MACRO) \
                    SLMN_STEP_TILE_BOTH(3, NT_TILES, s03, s13, ACC_MACRO) \
                    SLMN_STEP_TILE_BOTH(4, NT_TILES, s04, s14, ACC_MACRO) \
                    SLMN_STEP_TILE_BOTH(5, NT_TILES, s05, s15, ACC_MACRO) \
                    SLMN_STEP_TILE_BOTH(6, NT_TILES, s06, s16, ACC_MACRO) \
                    SLMN_STEP_TILE_BOTH(7, NT_TILES, s07, s17, ACC_MACRO) \
                } else { \
                    SLMN_STEP_TILE_ONE(0, NT_TILES, s00, ACC_MACRO) \
                    SLMN_STEP_TILE_ONE(1, NT_TILES, s01, ACC_MACRO) \
                    SLMN_STEP_TILE_ONE(2, NT_TILES, s02, ACC_MACRO) \
                    SLMN_STEP_TILE_ONE(3, NT_TILES, s03, ACC_MACRO) \
                    SLMN_STEP_TILE_ONE(4, NT_TILES, s04, ACC_MACRO) \
                    SLMN_STEP_TILE_ONE(5, NT_TILES, s05, ACC_MACRO) \
                    SLMN_STEP_TILE_ONE(6, NT_TILES, s06, ACC_MACRO) \
                    SLMN_STEP_TILE_ONE(7, NT_TILES, s07, ACC_MACRO) \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (!valid_g0) return; \
    const int row0 = g0 * 8 + lane, row1 = row0 + 8; \
    if ((NT_TILES) > 0 && nt_tiles > 0) WRITE_TILE8( 0, s00, s10); \
    if ((NT_TILES) > 1 && nt_tiles > 1) WRITE_TILE8( 8, s01, s11); \
    if ((NT_TILES) > 2 && nt_tiles > 2) WRITE_TILE8(16, s02, s12); \
    if ((NT_TILES) > 3 && nt_tiles > 3) WRITE_TILE8(24, s03, s13); \
    if ((NT_TILES) > 4 && nt_tiles > 4) WRITE_TILE8(32, s04, s14); \
    if ((NT_TILES) > 5 && nt_tiles > 5) WRITE_TILE8(40, s05, s15); \
    if ((NT_TILES) > 6 && nt_tiles > 6) WRITE_TILE8(48, s06, s16); \
    if ((NT_TILES) > 7 && nt_tiles > 7) WRITE_TILE8(56, s07, s17); \
}

DEFINE_Q_SLMN(q4_1, 16, 2, 16, 256, (size_t)nb * 128, (size_t)nb * 16, SLMN_LOAD_Q4_1, SLMN_ACC_DSIG, uint8, 1)
DEFINE_Q_SLMN(q4_1, 32, 4,  8, 256, (size_t)nb * 128, (size_t)nb * 16, SLMN_LOAD_Q4_1, SLMN_ACC_DSIG, uint8, 1)
DEFINE_Q_SLMN(q4_1, 64, 8,  8, 512, (size_t)nb * 128, (size_t)nb * 16, SLMN_LOAD_Q4_1, SLMN_ACC_DSIG, uint8, 1)

DEFINE_Q_SLMN(q5_k, 16, 2, 16, 256, (size_t)nb * 160, (size_t)nb * 10, SLMN_LOAD_Q5_K, SLMN_ACC_DSIG, uint8, 1)
DEFINE_Q_SLMN(q5_k, 32, 4,  8, 256, (size_t)nb * 160, (size_t)nb * 10, SLMN_LOAD_Q5_K, SLMN_ACC_DSIG, uint8, 1)
DEFINE_Q_SLMN(q5_k, 64, 8,  8, 512, (size_t)nb * 160, (size_t)nb * 10, SLMN_LOAD_Q5_K, SLMN_ACC_DSIG, uint8, 1)

DEFINE_Q_SLMN(q8_0, 16, 2, 16, 256, (size_t)nb * 256, (size_t)nb *  8, SLMN_LOAD_Q8_0, SLMN_ACC_NODSIG, int8, 0)
DEFINE_Q_SLMN(q8_0, 32, 4,  8, 256, (size_t)nb * 256, (size_t)nb *  8, SLMN_LOAD_Q8_0, SLMN_ACC_NODSIG, int8, 0)
DEFINE_Q_SLMN(q8_0, 64, 8,  8, 512, (size_t)nb * 256, (size_t)nb *  8, SLMN_LOAD_Q8_0, SLMN_ACC_NODSIG, int8, 0)

/* Subgroup-per-row Gated Delta Net recurrence for prefill & decode.
 * For S == 128: each subgroup owns 1 row `r = r_base + sg_id`, keeps all S=128
 * state elements in registers across 8-token SLM-buffered chunks.
 * Falls back cleanly to single-token reduction loop when S != 128. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_recurrence_v2(
    __global const float * restrict q_in, int ld_q,
    __global const float * restrict k_in, int ld_k,
    __global const float * restrict v_in, int ld_v,
    __global const float * restrict decay,
    __global const float * restrict beta,
    __global float * restrict state,
    __global float * restrict out, int ld_out,
    int n_tok, int H_k, int H_v, int S)
{
    __local float q_slm[8][128];
    __local float k_slm[8][128];
    __local float d_slm[8];
    __local float b_slm[8];
    __local float v_slm[8][8];
    __local float o_slm[8][8];

    const int rb_per_hv = (S + 7) >> 3;
    const int gid    = (int)get_group_id(0);
    const int hv     = gid / rb_per_hv;
    if (hv >= H_v) return;
    const int r_blk  = gid - hv * rb_per_hv;
    const int sg_id  = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int hk     = hv % H_k;
    const int r      = r_blk * 8 + sg_id;
    const int lid    = sg_id * 8 + lane;

    if (S == 128) {
        __global float *st_row = state + ((size_t)hv * 128 + r) * 128;
        float8 s0 = vload8(0, st_row + lane * 8);
        float8 s1 = vload8(0, st_row + 64 + lane * 8);
        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int bk = n_tok - t0 < 8 ? n_tok - t0 : 8;
            if (sg_id < bk) {
                int t = t0 + sg_id;
                const __global float *qp = q_in + (size_t)t * ld_q + (size_t)hk * 128;
                const __global float *kp = k_in + (size_t)t * ld_k + (size_t)hk * 128;
                vstore8(vload8(0, qp + lane * 8),      0, &q_slm[sg_id][lane * 8]);
                vstore8(vload8(0, qp + 64 + lane * 8), 0, &q_slm[sg_id][64 + lane * 8]);
                vstore8(vload8(0, kp + lane * 8),      0, &k_slm[sg_id][lane * 8]);
                vstore8(vload8(0, kp + 64 + lane * 8), 0, &k_slm[sg_id][64 + lane * 8]);
                v_slm[sg_id][lane] = v_in[(size_t)t * ld_v + (size_t)hv * 128 + (size_t)r_blk * 8 + lane];
                if (lane == 0) {
                    d_slm[sg_id] = decay[(size_t)t * H_v + hv];
                    b_slm[sg_id] = beta[(size_t)t * H_v + hv];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#define GDN_V2_STEP(ti) do { \
    float8 kv0 = vload8(0, &k_slm[(ti)][lane * 8]); \
    float8 kv1 = vload8(0, &k_slm[(ti)][64 + lane * 8]); \
    float8 qv0 = vload8(0, &q_slm[(ti)][lane * 8]); \
    float8 qv1 = vload8(0, &q_slm[(ti)][64 + lane * 8]); \
    float8 mk8 = fma(s0, kv0, s1 * kv1); \
    float mk = sub_group_reduce_add(mk8.s0 + mk8.s1 + mk8.s2 + mk8.s3 + mk8.s4 + mk8.s5 + mk8.s6 + mk8.s7); \
    float dec = d_slm[(ti)]; \
    float bet = b_slm[(ti)]; \
    float dj  = (v_slm[(ti)][sg_id] - dec * mk) * bet; \
    s0 = fma(dec, s0, dj * kv0); \
    s1 = fma(dec, s1, dj * kv1); \
    float8 oq8 = fma(s0, qv0, s1 * qv1); \
    float oq = sub_group_reduce_add(oq8.s0 + oq8.s1 + oq8.s2 + oq8.s3 + oq8.s4 + oq8.s5 + oq8.s6 + oq8.s7); \
    if (lane == 0) o_slm[(ti)][sg_id] = oq; \
} while (0)
            if (bk == 8) {
                #pragma unroll 8
                for (int ti = 0; ti < 8; ti++) GDN_V2_STEP(ti);
            } else {
                for (int ti = 0; ti < bk; ti++) GDN_V2_STEP(ti);
            }
#undef GDN_V2_STEP
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg_id < bk) {
                int t = t0 + sg_id;
                out[(size_t)t * ld_out + (size_t)hv * 128 + (size_t)r_blk * 8 + lane] = o_slm[sg_id][lane];
            }
            if (t0 + 8 < n_tok) barrier(CLK_LOCAL_MEM_FENCE);
        }
        vstore8(s0, 0, st_row + lane * 8);
        vstore8(s1, 0, st_row + 64 + lane * 8);
        return;
    }

    __local float *q_s = &q_slm[0][0];
    __local float *k_s = &k_slm[0][0];
    for (int t = 0; t < n_tok; t++) {
        for (int i = lid; i < S; i += 64) {
            q_s[i] = q_in[(size_t)t * ld_q + (size_t)hk * S + i];
            k_s[i] = k_in[(size_t)t * ld_k + (size_t)hk * S + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r < S) {
            __global float *row = state + ((size_t)hv * S + r) * S;
            float dec = decay[(size_t)t * H_v + hv];
            float bet = beta[(size_t)t * H_v + hv];
            float mk = 0.0f;
            for (int i = lane; i < S; i += 8) mk = fma(row[i], k_s[i], mk);
            mk = sub_group_reduce_add(mk);
            float dj = (v_in[(size_t)t * ld_v + (size_t)hv * S + r] - dec * mk) * bet;
            float oq = 0.0f;
            for (int i = lane; i < S; i += 8) {
                float rv = fma(dec, row[i], dj * k_s[i]);
                row[i] = rv;
                oq = fma(rv, q_s[i], oq);
            }
            oq = sub_group_reduce_add(oq);
            if (lane == 0) out[(size_t)t * ld_out + (size_t)hv * S + r] = oq;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/* ============================================================================
 * Wide XMX FlashAttention Kernels (D = 256 and D = 512, arbitrary GQA = H/KV)
 * ============================================================================ */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void attn_flash_xmx_d256(
    __global const float *q, int ld_q,
    __global const half *kc,
    __global const half *vc,
    __global const float *gate, int ld_gate,
    __global float *out, int ld_out,
    __global half *out_f16,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D, int heads_per_wg)
{
    __local half k_slm[2][16][256];
    __local uint v_slm[2][8][256];

    const int gqa        = H / KV;
    const int head_tiles = gqa / heads_per_wg;
    const int kv_blk     = (int)get_group_id(0);
    const int kvh        = kv_blk / head_tiles;
    const int ht         = kv_blk - kvh * head_tiles;
    const int tok_per_wg = (8 / heads_per_wg) * 8;
    const int t_base     = (int)get_group_id(1) * tok_per_wg;

    const int sg_id = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int grp_head = sg_id & (heads_per_wg - 1);
    const int tok_blk  = sg_id / heads_per_wg;
    const int h        = kvh * gqa + ht * heads_per_wg + grp_head;
    const int tok_base = t_base + tok_blk * 8;

    int8 q_reg[16];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            __global const float *qh = q + (size_t)t * ld_q + (size_t)h * 256;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                int d = s * 16 + lane * 2;
                ((uint *)&q_reg[s])[r] = as_uint(convert_half2((float2)(qh[d], qh[d + 1])));
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 16; s++) ((uint *)&q_reg[s])[r] = 0u;
        }
    }

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + tok_per_wg - 1 < n_tok) ? (t_base + tok_per_wg - 1) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    float m_curr[8], l_curr[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_curr[r] = -INFINITY; l_curr[r] = 0.0f; }
    float8 out_acc[32];
    #pragma unroll
    for (int d_blk = 0; d_blk < 32; d_blk++) out_acc[d_blk] = 0.0f;

    #define LOAD_KV_TILE_D256(buf_idx, base_k) do { \
        int ki0 = sg_id * 2, ki1 = ki0 + 1; \
        int k_idx0 = (base_k) + ki0, k_idx1 = (base_k) + ki1; \
        half8 v0[4], v1[4]; \
        _Pragma("unroll") \
        for (int c = 0; c < 4; c++) { v0[c] = (half8)0; v1[c] = (half8)0; } \
        if (k_idx0 < k_wg_end) { \
            int slot0 = win > 0 ? (k_idx0 % cap_a) : k_idx0; \
            size_t kv_off0 = ((size_t)slot0 * KV + kvh) * 256; \
            _Pragma("unroll") \
            for (int c = 0; c < 4; c++) { \
                vstore8(vload8(0, kc + kv_off0 + lane * 8 + c * 64), 0, &k_slm[buf_idx][ki0][lane * 8 + c * 64]); \
                v0[c] = vload8(0, vc + kv_off0 + lane * 8 + c * 64); \
            } \
        } \
        if (k_idx1 < k_wg_end) { \
            int slot1 = win > 0 ? (k_idx1 % cap_a) : k_idx1; \
            size_t kv_off1 = ((size_t)slot1 * KV + kvh) * 256; \
            _Pragma("unroll") \
            for (int c = 0; c < 4; c++) { \
                vstore8(vload8(0, kc + kv_off1 + lane * 8 + c * 64), 0, &k_slm[buf_idx][ki1][lane * 8 + c * 64]); \
                v1[c] = vload8(0, vc + kv_off1 + lane * 8 + c * 64); \
            } \
        } \
        _Pragma("unroll") \
        for (int c = 0; c < 4; c++) { \
            uint8 pk; \
            pk.s0 = as_uint((half2)(v0[c].s0, v1[c].s0)); pk.s1 = as_uint((half2)(v0[c].s1, v1[c].s1)); \
            pk.s2 = as_uint((half2)(v0[c].s2, v1[c].s2)); pk.s3 = as_uint((half2)(v0[c].s3, v1[c].s3)); \
            pk.s4 = as_uint((half2)(v0[c].s4, v1[c].s4)); pk.s5 = as_uint((half2)(v0[c].s5, v1[c].s5)); \
            pk.s6 = as_uint((half2)(v0[c].s6, v1[c].s6)); pk.s7 = as_uint((half2)(v0[c].s7, v1[c].s7)); \
            vstore8(pk, 0, &v_slm[buf_idx][sg_id][lane * 8 + c * 64]); \
        } \
    } while (0)

    int buf = 0;
    if (k_wg_start < k_wg_end) {
        LOAD_KV_TILE_D256(0, k_wg_start);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        int next_base = k_base + 16;
        int next_buf  = buf ^ 1;
        if (next_base < k_wg_end) LOAD_KV_TILE_D256(next_buf, next_base);

        float8 acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; s++) {
            int8 b_val0 = as_int8(vload8(0, (__local const uint *)&k_slm[buf][lane + 0][s * 16]));
            int8 b_val1 = as_int8(vload8(0, (__local const uint *)&k_slm[buf][lane + 8][s * 16]));
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[s], b_val0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[s], b_val1, acc1);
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
                for (int d_blk = 0; d_blk < 32; d_blk++) ((float *)&out_acc[d_blk])[r] *= alpha;
                hp0 = (half)p0; hp1 = (half)p1;
            }
            uint up0 = (uint)as_ushort(hp0), up1 = (uint)as_ushort(hp1);
            ushort h_ev = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e)     : intel_sub_group_shuffle(up1, src_e));
            ushort h_od = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e + 1) : intel_sub_group_shuffle(up1, src_e + 1));
            ((uint *)&p_a)[r] = h_ev | (h_od << 16);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 32; d_blk++) {
            int8 b_val;
            #pragma unroll
            for (int j = 0; j < 8; j++) ((uint *)&b_val)[j] = v_slm[buf][j][d_blk * 8 + lane];
            out_acc[d_blk] = intel_sub_group_f16_f16_matrix_mad_k16(p_a, b_val, out_acc[d_blk]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        buf = next_buf;
    }
    #undef LOAD_KV_TILE_D256

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            float inv_l = l_curr[r] > 0.0f ? native_recip(l_curr[r]) : 0.0f;
            float sc_base = (gate && ld_gate == H) ? (inv_l * native_recip(1.0f + native_exp(-gate[(size_t)t * ld_gate + h]))) : inv_l;
            int elem_gate = (gate && ld_gate > H);
            __global const float *gptr = elem_gate ? (gate + (size_t)t * ld_gate + (size_t)h * 512 + 256) : 0;
            if (out_f16) {
                __global half *out_h = out_f16 + (size_t)t * ld_out + (size_t)h * 256;
                #pragma unroll
                for (int d_blk = 0; d_blk < 32; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_h[d_blk * 8 + lane] = (half)ov;
                }
            }
            if (out) {
                __global float *out_f = out + (size_t)t * ld_out + (size_t)h * 256;
                #pragma unroll
                for (int d_blk = 0; d_blk < 32; d_blk++) {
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
    int n_tok, int H, int KV, int D, int heads_per_wg)
{
    __local half  k_slm[16][512];
    __local uint  v_slm[8][512];
    __local float s_red[4][2][8][16];

    const int gqa        = H / KV;
    const int head_tiles = gqa / heads_per_wg;
    const int kv_blk     = (int)get_group_id(0);
    const int kvh        = kv_blk / head_tiles;
    const int ht         = kv_blk - kvh * head_tiles;
    const int tok_per_wg = (4 / heads_per_wg) * 8;
    const int t_base     = (int)get_group_id(1) * tok_per_wg;

    const int sg_id    = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int d_half   = sg_id & 1;
    const int pair_id  = sg_id >> 1;
    const int grp_head = pair_id & (heads_per_wg - 1);
    const int tok_blk  = pair_id / heads_per_wg;
    const int h        = kvh * gqa + ht * heads_per_wg + grp_head;
    const int tok_base = t_base + tok_blk * 8;
    const int d_off    = d_half * 256;

    int8 q_reg[16];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = tok_base + r;
        if (t < n_tok && h < H) {
            __global const float *qh = q + (size_t)t * ld_q + (size_t)h * 512 + d_off;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                int d = s * 16 + lane * 2;
                ((uint *)&q_reg[s])[r] = as_uint(convert_half2((float2)(qh[d], qh[d + 1])));
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 16; s++) ((uint *)&q_reg[s])[r] = 0u;
        }
    }

    const int t_wg_min   = t_base < n_tok ? t_base : n_tok - 1;
    const int t_wg_max   = (t_base + tok_per_wg - 1 < n_tok) ? (t_base + tok_per_wg - 1) : (n_tok - 1);
    const int k_wg_start = win > 0 ? (pos0 + t_wg_min + 1 - win > 0 ? pos0 + t_wg_min + 1 - win : 0) : 0;
    const int k_wg_end   = pos0 + t_wg_max + 1;

    float m_curr[8], l_curr[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_curr[r] = -INFINITY; l_curr[r] = 0.0f; }
    float8 out_acc[32];
    #pragma unroll
    for (int d_blk = 0; d_blk < 32; d_blk++) out_acc[d_blk] = 0.0f;

    for (int k_base = k_wg_start; k_base < k_wg_end; k_base += 16) {
        int ki0 = sg_id * 2, ki1 = ki0 + 1;
        int k_idx0 = k_base + ki0, k_idx1 = k_base + ki1;
        half8 v0[8], v1[8];
        #pragma unroll
        for (int c = 0; c < 8; c++) { v0[c] = (half8)0; v1[c] = (half8)0; }
        if (k_idx0 < k_wg_end) {
            int slot0 = win > 0 ? (k_idx0 % cap_a) : k_idx0;
            size_t kv_off0 = ((size_t)slot0 * KV + kvh) * 512;
            #pragma unroll
            for (int c = 0; c < 8; c++) {
                vstore8(vload8(0, kc + kv_off0 + lane * 8 + c * 64), 0, &k_slm[ki0][lane * 8 + c * 64]);
                v0[c] = vload8(0, vc + kv_off0 + lane * 8 + c * 64);
            }
        }
        if (k_idx1 < k_wg_end) {
            int slot1 = win > 0 ? (k_idx1 % cap_a) : k_idx1;
            size_t kv_off1 = ((size_t)slot1 * KV + kvh) * 512;
            #pragma unroll
            for (int c = 0; c < 8; c++) {
                vstore8(vload8(0, kc + kv_off1 + lane * 8 + c * 64), 0, &k_slm[ki1][lane * 8 + c * 64]);
                v1[c] = vload8(0, vc + kv_off1 + lane * 8 + c * 64);
            }
        }
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            uint8 pk;
            pk.s0 = as_uint((half2)(v0[c].s0, v1[c].s0)); pk.s1 = as_uint((half2)(v0[c].s1, v1[c].s1));
            pk.s2 = as_uint((half2)(v0[c].s2, v1[c].s2)); pk.s3 = as_uint((half2)(v0[c].s3, v1[c].s3));
            pk.s4 = as_uint((half2)(v0[c].s4, v1[c].s4)); pk.s5 = as_uint((half2)(v0[c].s5, v1[c].s5));
            pk.s6 = as_uint((half2)(v0[c].s6, v1[c].s6)); pk.s7 = as_uint((half2)(v0[c].s7, v1[c].s7));
            vstore8(pk, 0, &v_slm[sg_id][lane * 8 + c * 64]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; s++) {
            int8 b_val0 = as_int8(vload8(0, (__local const uint *)&k_slm[lane + 0][d_off + s * 16]));
            int8 b_val1 = as_int8(vload8(0, (__local const uint *)&k_slm[lane + 8][d_off + s * 16]));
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
                for (int d_blk = 0; d_blk < 32; d_blk++) ((float *)&out_acc[d_blk])[r] *= alpha;
                hp0 = (half)p0; hp1 = (half)p1;
            }
            uint up0 = (uint)as_ushort(hp0), up1 = (uint)as_ushort(hp1);
            ushort h_ev = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e)     : intel_sub_group_shuffle(up1, src_e));
            ushort h_od = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e + 1) : intel_sub_group_shuffle(up1, src_e + 1));
            ((uint *)&p_a)[r] = h_ev | (h_od << 16);
        }

        #pragma unroll
        for (int d_blk = 0; d_blk < 32; d_blk++) {
            int8 b_val;
            #pragma unroll
            for (int j = 0; j < 8; j++) ((uint *)&b_val)[j] = v_slm[j][d_off + d_blk * 8 + lane];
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
            if (out_f16) {
                __global half *out_h = out_f16 + (size_t)t * ld_out + (size_t)h * 512 + d_off;
                #pragma unroll
                for (int d_blk = 0; d_blk < 32; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_h[d_blk * 8 + lane] = (half)ov;
                }
            }
            if (out) {
                __global float *out_f = out + (size_t)t * ld_out + (size_t)h * 512 + d_off;
                #pragma unroll
                for (int d_blk = 0; d_blk < 32; d_blk++) {
                    float ov = ((float *)&out_acc[d_blk])[r] * sc_base;
                    if (elem_gate) ov *= native_recip(1.0f + native_exp(-gptr[d_blk * 8 + lane]));
                    out_f[d_blk * 8 + lane] = ov;
                }
            }
        }
    }
}
