/* XMX quantized GEMM, fused gate+up, and grouped MoE kernels. */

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
    __local uint  slm_q[16][64];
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
                vstore8(qu, 0, &slm_q[bi][tm << 3]);
            } else if (bi < bk) {
                slm_d[bi][tm] = 0.0f; slm_bias[bi][tm] = 0;
                vstore8((uint8)0, 0, &slm_q[bi][tm << 3]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                    ushort raw_s1 = intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8));
                    int8 qa0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][0]));
                    int8 bz0 = vload8(0, &slm_bias[bi][0]);
                    float8 da0 = vload8(0, &slm_d[bi][0]);
                    uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                    uint8 wb1 = (uint8)(pk1 & 0x0f0f0f0fu, (pk1 >> 4) & 0x0f0f0f0fu);
                    s0 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb0, bz0)), da0 * (float)as_half(raw_s0), s0);
                    s1 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb1, bz0)), da0 * (float)as_half(raw_s1), s1);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint8 wb0 = (uint8)(pk0 & 0x0f0f0f0fu, (pk0 >> 4) & 0x0f0f0f0fu);
                    ushort raw_s0 = intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8));
                    int8 qa0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][0]));
                    int8 bz0 = vload8(0, &slm_bias[bi][0]);
                    float8 da0 = vload8(0, &slm_d[bi][0]);
                    s0 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wb0, bz0)), da0 * (float)as_half(raw_s0), s0);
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
    __local uint  slm_q[16][64];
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
                vstore8(qu, 0, &slm_q[bi][tm << 3]);
            } else if (bi < bk) {
                slm_d[bi][tm] = 0.0f; slm_dsig[bi][tm] = 0.0f;
                vstore8((uint8)0, 0, &slm_q[bi][tm << 3]);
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
                int8 qa0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][0]));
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
    __local uint  slm_q[8][64];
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
                vstore8(qu, 0, &slm_q[bi][tm << 3]);
            } else {
                slm_d[bi][tm] = 0.0f; slm_dsig[bi][tm] = 0.0f;
                vstore8((uint8)0, 0, &slm_q[bi][tm << 3]);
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
                int8 qa0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[sb][0]));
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
    __local uint  slm_q[16][64];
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
                vstore8(qu, 0, &slm_q[bi][tm << 3]);
            } else if (bi < bk) {
                slm_d[bi][tm] = 0.0f;
                vstore8((uint8)0, 0, &slm_q[bi][tm << 3]);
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
                int8 qa0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][0]));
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


/* Adaptive 2D workgroup L2 swizzle: remap (wg_t, wg_r) into column stripes of G token-WGs
 * when _n_wg_t >= 8 (n_tok >= 512) and nb >= 192 (K >= 6144), so qa stays in the 8 MiB L2:
 * G=4 at n=512 or nb>320 (2.46-4.91 MiB/pass), G=8 at n>=1024 & nb<=320 (4.91 MiB/pass). */
#define ADAPTIVE_SWIZZLE_WG_T_R(wg_t, wg_r, nb_val) \
    const int _raw_t  = (int)get_group_id(0); \
    const int _raw_r  = (int)get_group_id(1); \
    const int _n_wg_t = (int)get_num_groups(0); \
    if (_n_wg_t >= 8 && (nb_val) >= 192) { \
        const int _G         = (_n_wg_t <= 8 || (nb_val) > 320) ? 4 : 8; \
        const int _n_wg_r    = (int)get_num_groups(1); \
        const int _lin       = _raw_r * _n_wg_t + _raw_t; \
        const int _t_blk     = _lin / (_G * _n_wg_r); \
        const int _rem       = _lin % (_G * _n_wg_r); \
        const int _t_base_wg = _t_blk * _G; \
        const int _g_cur     = (_t_base_wg + _G <= _n_wg_t) ? _G : (_n_wg_t - _t_base_wg); \
        wg_r = _rem / _g_cur; \
        wg_t = _t_base_wg + (_rem % _g_cur); \
    } else { \
        wg_t = _raw_t; \
        wg_r = _raw_r; \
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

    int wg_t, wg_r;
    ADAPTIVE_SWIZZLE_WG_T_R(wg_t, wg_r, nb);
    SELECT_TASK(wg_r);

    const int sg_id = get_sub_group_id();       /* 0..15 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..127 */
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = wg_t * 64;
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
    int8 _q0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(tA) << 6])); \
    int8 _q1 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(tB) << 6])); \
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
    int8 _q  = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(t_idx) << 6])); \
    int8 _d0 = intel_sub_group_i8_i8_matrix_mad_k32(_q, wb0, (int8)0); \
    float8 _da = vload8(0, &slm_d[(bi_idx)][(t_idx) * 8]); \
    (a0) = fma(convert_float8(_d0), _da * ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        const int slm_lim = nt_tiles << 6;
        for (int idx = lid; idx < slm_lim; idx += 128) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti] = *(__global const float *)ab;
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                vstore8(qu, 0, &slm_q[bi][qoff]);
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f;
                vstore8((uint8)0, 0, &slm_q[bi][qoff]);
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
                            int8 _q0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][0]));
                            float8 _da0 = vload8(0, &slm_d[bi][0]);
                            s00 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb0, (int8)0)), _da0 * ws0, s00);
                            s10 = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb1, (int8)0)), _da0 * ws1, s10);
                        }
                        for (int t = 2; t < nt_tiles; t++) {
                            int8 _qt = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][t << 6]));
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

/* Fused Q4_0 gate + up + activation + block_q8 quantization kernel for gpu_pipe (n_tok >= 32):
 * local_size = 64 (8 subgroups), 64 output columns x 64 tokens per WG.
 * Each subgroup computes both gate and up for 1 col-tile (8 cols) x 8 token-tiles (64 tokens),
 * sharing SLM qa loads across both matrices, then stages activated FP32 outputs into slm_q
 * (64 tokens x 64 cols = 4096 floats = 16384 B, 0 extra SLM) and writes quantized block_q8. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_gate_up_act_slm64(
    __global const uchar *wqs_gate, __global const half *wd_gate,
    __global const uchar *wqs_up,   __global const half *wd_up,
    __global const uchar * restrict qa_bytes,
    __global uchar * restrict qa_out,
    int qstride_out_bytes, int qstride_bytes, int n_tok, int nb, int FF, int act_type)
{
    __local uint slm_buf[8192];
    __local uint  (*slm_q)[512] = (__local uint  (*)[512])slm_buf;
    __local float (*slm_d)[64]  = (__local float (*)[64])(slm_buf + 4096);

    const int wg_t = (int)get_group_id(0);
    const int wg_r = (int)get_group_id(1);

    const int sg_id = get_sub_group_id();       /* 0..15 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..127 */
    const int g0    = wg_r * 16 + sg_id;
    const int tb    = wg_t * 64;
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
    int8 _q0   = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(tA) << 6])); \
    int8 _q1   = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(tB) << 6])); \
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
    int8 _q   = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(t_idx) << 6])); \
    float8 _da = vload8(0, &slm_d[(bi_idx)][(t_idx) * 8]); \
    int8 _dg = intel_sub_group_i8_i8_matrix_mad_k32(_q, wbg, (int8)0); \
    int8 _du = intel_sub_group_i8_i8_matrix_mad_k32(_q, wbu, (int8)0); \
    (ag) = fma(convert_float8(_dg), _da * wsg, (ag)); \
    (au) = fma(convert_float8(_du), _da * wsu, (au)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        const int slm_lim = nt_tiles << 6;
        for (int idx = lid; idx < slm_lim; idx += 128) {
            int bi = idx & 7, ti = idx >> 3;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][ti] = *(__global const float *)ab;
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                vstore8(qu, 0, &slm_q[bi][qoff]);
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f;
                vstore8((uint8)0, 0, &slm_q[bi][qoff]);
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
    __local float *slm_tile = (__local float *)slm_buf;
    const int col_local  = (sg_id << 3) | lane;
    const int col_global = (wg_r << 7) | col_local;
    const int col_valid  = (col_global < FF);

#define STAGE_GU_TILE8(t_base, vg, vu) do { \
    if ((t_base) < nbt) { \
        float8 _act = col_valid ? act_mul8((vg), (vu), act_type) : (float8)0.0f; \
        __local float *sp = &slm_tile[((t_base) << 7) | col_local]; \
        sp[0 * 128] = _act.s0; \
        if ((t_base) + 1 < nbt) sp[1 * 128] = _act.s1; \
        if ((t_base) + 2 < nbt) sp[2 * 128] = _act.s2; \
        if ((t_base) + 3 < nbt) sp[3 * 128] = _act.s3; \
        if ((t_base) + 4 < nbt) sp[4 * 128] = _act.s4; \
        if ((t_base) + 5 < nbt) sp[5 * 128] = _act.s5; \
        if ((t_base) + 6 < nbt) sp[6 * 128] = _act.s6; \
        if ((t_base) + 7 < nbt) sp[7 * 128] = _act.s7; \
    } \
} while (0)

    STAGE_GU_TILE8( 0, sg0, su0);
    if (nt_tiles > 1) STAGE_GU_TILE8( 8, sg1, su1);
    if (nt_tiles > 2) STAGE_GU_TILE8(16, sg2, su2);
    if (nt_tiles > 3) STAGE_GU_TILE8(24, sg3, su3);
    if (nt_tiles > 4) STAGE_GU_TILE8(32, sg4, su4);
    if (nt_tiles > 5) STAGE_GU_TILE8(40, sg5, su5);
    if (nt_tiles > 6) STAGE_GU_TILE8(48, sg6, su6);
    if (nt_tiles > 7) STAGE_GU_TILE8(56, sg7, su7);
#undef STAGE_GU_TILE8

    barrier(CLK_LOCAL_MEM_FENCE);

    const int n_blks_wg = nbt << 2;
    for (int idx = sg_id; idx < n_blks_wg; idx += 16) {
        const int tm  = idx >> 2;
        const int b   = idx & 3;
        const int blk = (wg_r << 2) + b;
        if ((blk << 5) < FF) {
            float4 v = vload4(0, &slm_tile[(tm << 7) | (b << 5) | (lane << 2)]);
            store_q8_block4(v, lane, qa_out + (size_t)(tb + tm) * qstride_out_bytes + (size_t)blk * 40);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_gate_up_act_slm8(
    __global const uchar *wqs_gate, __global const half *wd_gate,
    __global const uchar *wqs_up,   __global const half *wd_up,
    __global const uchar * restrict qa_bytes,
    __global uchar * restrict qa_out,
    int qstride_out_bytes, int qstride_bytes, int n_tok, int nb, int FF, int act_type)
{
    __local uint  slm_q[16][64];
    __local float slm_d[16][8];
    __local int   slm_bias[16][8];

    const int wg_t = (int)get_group_id(0);
    const int wg_r = (int)get_group_id(1);

    const int sg_id = get_sub_group_id();       /* 0..7 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..63 */
    const int g0    = wg_r * 8 + sg_id;
    const int tb    = wg_t * 8;
    const int valid_g0 = (g0 * 8 < FF);
    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;

    __global const uint *wpg = (__global const uint *)(wqs_gate + (size_t)g0 * nb * 128);
    __global const half *dpg = wd_gate + (size_t)g0 * nb * 8;
    __global const uint *wpu = (__global const uint *)(wqs_up   + (size_t)g0 * nb * 128);
    __global const half *dpu = wd_up   + (size_t)g0 * nb * 8;

    float8 sg0 = 0.0f, su0 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int bk = nb - b0 < 16 ? nb - b0 : 16;
        for (int idx = lid; idx < 128; idx += 64) {
            int bi = idx & 15, tm = idx >> 4;
            if (bi < bk && tm < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + tm) * qstride_bytes + (size_t)(b0 + bi) * 40;
                slm_d[bi][tm]    = *(__global const float *)ab;
                slm_bias[bi][tm] = -8 * (int)(*(__global const short *)(ab + 4));
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                vstore8(qu, 0, &slm_q[bi][tm << 3]);
            } else if (bi < bk) {
                slm_d[bi][tm] = 0.0f; slm_bias[bi][tm] = 0;
                vstore8((uint8)0, 0, &slm_q[bi][tm << 3]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pkg = intel_sub_group_block_read4(wpg + (size_t)b * 32);
                uint4 pku = intel_sub_group_block_read4(wpu + (size_t)b * 32);
                ushort raw_sg = intel_sub_group_block_read_us((__global const ushort *)(dpg + (size_t)b * 8));
                ushort raw_su = intel_sub_group_block_read_us((__global const ushort *)(dpu + (size_t)b * 8));
                int8 qa0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][0]));
                int8 bz0 = vload8(0, &slm_bias[bi][0]);
                float8 da0 = vload8(0, &slm_d[bi][0]);
                uint8 wbg = (uint8)(pkg & 0x0f0f0f0fu, (pkg >> 4) & 0x0f0f0f0fu);
                uint8 wbu = (uint8)(pku & 0x0f0f0f0fu, (pku >> 4) & 0x0f0f0f0fu);
                sg0 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wbg, bz0)), da0 * (float)as_half(raw_sg), sg0);
                su0 = fma(convert_float8(intel_sub_group_i8_u8_matrix_mad_k32(qa0, wbu, bz0)), da0 * (float)as_half(raw_su), su0);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float *slm_tile = (__local float *)&slm_q[0][0];
    const int col_local  = (sg_id << 3) | lane;
    const int col_global = (wg_r << 6) | col_local;
    const int col_valid  = (col_global < FF);
    float8 act = col_valid ? act_mul8(sg0, su0, act_type) : (float8)0.0f;
    __local float *sp = &slm_tile[col_local];
    sp[0 * 64] = act.s0;
    if (1 < nbt) sp[1 * 64] = act.s1;
    if (2 < nbt) sp[2 * 64] = act.s2;
    if (3 < nbt) sp[3 * 64] = act.s3;
    if (4 < nbt) sp[4 * 64] = act.s4;
    if (5 < nbt) sp[5 * 64] = act.s5;
    if (6 < nbt) sp[6 * 64] = act.s6;
    if (7 < nbt) sp[7 * 64] = act.s7;

    barrier(CLK_LOCAL_MEM_FENCE);

    const int n_blks_wg = nbt << 1;
    for (int idx = sg_id; idx < n_blks_wg; idx += 8) {
        const int tm  = idx >> 1;
        const int b   = idx & 1;
        const int blk = (wg_r << 1) + b;
        if ((blk << 5) < FF) {
            float4 v = vload4(0, &slm_tile[(tm << 6) | (b << 5) | (lane << 2)]);
            store_q8_block4(v, lane, qa_out + (size_t)(tb + tm) * qstride_out_bytes + (size_t)blk * 40);
        }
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

#define SLMN_POST_DSIG(acc, d, ws, wm, da, ds) \
    (acc) = fma(convert_float8((d)), (da) * (ws), fma((ds), (wm), (acc)))

#define SLMN_POST_NODSIG(acc, d, ws, wm, da, ds) \
    (acc) = fma(convert_float8((d)), (da) * (ws), (acc))

#define SLMN_STEP_PAIR(tA, tB, NT_TILES, s0A, s1A, s0B, s1B, DPAS_FN, POST_MACRO, USE_DSIG) \
    if ((NT_TILES) > (tA)) { \
        int8 _q0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][(tA) << 6])); \
        int8 _q1 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][(tB) << 6])); \
        int8 _d0 = DPAS_FN(_q0, wb0, (int8)0); \
        int8 _d1 = DPAS_FN(_q0, wb1, (int8)0); \
        int8 _d2 = DPAS_FN(_q1, wb0, (int8)0); \
        int8 _d3 = DPAS_FN(_q1, wb1, (int8)0); \
        float8 _da0 = vload8(0, &slm_d[bi][(tA) * 8]); \
        float8 _da1 = vload8(0, &slm_d[bi][(tB) * 8]); \
        float8 _ds0 = (USE_DSIG) ? vload8(0, &slm_dsig[(USE_DSIG) ? (bi) : 0][(USE_DSIG) ? ((tA) * 8) : 0]) : (float8)0.0f; \
        float8 _ds1 = (USE_DSIG) ? vload8(0, &slm_dsig[(USE_DSIG) ? (bi) : 0][(USE_DSIG) ? ((tB) * 8) : 0]) : (float8)0.0f; \
        POST_MACRO(s0A, _d0, ws0, wm0, _da0, _ds0); \
        POST_MACRO(s1A, _d1, ws1, wm1, _da0, _ds0); \
        POST_MACRO(s0B, _d2, ws0, wm0, _da1, _ds1); \
        POST_MACRO(s1B, _d3, ws1, wm1, _da1, _ds1); \
    }

#define SLMN_STEP_TILE_ONE(t, NT_TILES, s0x, DPAS_FN, POST_MACRO) \
    if ((NT_TILES) > (t)) { \
        int8 qa_ = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][(t) << 6])); \
        float8 da_ = vload8(0, &slm_d[bi][(t) * 8]); \
        int8 _d0 = DPAS_FN(qa_, wb0, (int8)0); \
        POST_MACRO(s0x, _d0, ws0, wm0, da_, vload8(0, &slm_dsig[bi][(t) * 8])); \
    }

#define DEFINE_Q_SLMN(SUFFIX, NT_TOK, NT_TILES, BK_STEP, IDX_LIM, WP_STRIDE, DP_STRIDE, LOAD_MACRO, DPAS_FN, POST_MACRO, WB_TYPE, USE_DSIG) \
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
    int _sw_t = (int)get_group_id(1), _sw_r = (int)get_group_id(0); \
    if ((NT_TOK) == 64) { \
        ADAPTIVE_SWIZZLE_WG_T_R(_sw_t, _sw_r, nb); \
    } \
    SELECT_TASK(_sw_r); \
    const int sg_id = get_sub_group_id(); \
    const int lane  = get_sub_group_local_id(); \
    const int lid   = sg_id * 8 + lane; \
    const int g0    = (local_wg * ((NT_TOK) == 64 ? 16 : 8) + sg_id) * 2; \
    const int tb    = _sw_t * (NT_TOK); \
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
        for (int idx = lid; idx < (IDX_LIM); idx += ((NT_TOK) == 64 ? 128 : 64)) { \
            int bi = idx & ((BK_STEP) - 1); \
            int ti = idx >> ((BK_STEP) == 16 ? 4 : 3); \
            int tile = ti >> 3, tm = ti & 7; \
            int qoff = (tile << 6) | (tm << 3); \
            if (bi < bk && ti < nbt) { \
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40; \
                float da_v = *(__global const float *)ab; \
                slm_d[bi][ti] = da_v; \
                if (USE_DSIG) slm_dsig[bi][ti] = da_v * (float)(*(__global const short *)(ab + 4)); \
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6))); \
                vstore8(qu, 0, &slm_q[bi][qoff]); \
            } else if (bi < bk) { \
                slm_d[bi][ti] = 0.0f; \
                if (USE_DSIG) slm_dsig[bi][ti] = 0.0f; \
                vstore8((uint8)0, 0, &slm_q[bi][qoff]); \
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
                    SLMN_STEP_PAIR(0, 1, NT_TILES, s00, s10, s01, s11, DPAS_FN, POST_MACRO, USE_DSIG) \
                    SLMN_STEP_PAIR(2, 3, NT_TILES, s02, s12, s03, s13, DPAS_FN, POST_MACRO, USE_DSIG) \
                    SLMN_STEP_PAIR(4, 5, NT_TILES, s04, s14, s05, s15, DPAS_FN, POST_MACRO, USE_DSIG) \
                    SLMN_STEP_PAIR(6, 7, NT_TILES, s06, s16, s07, s17, DPAS_FN, POST_MACRO, USE_DSIG) \
                } else { \
                    SLMN_STEP_TILE_ONE(0, NT_TILES, s00, DPAS_FN, POST_MACRO) \
                    SLMN_STEP_TILE_ONE(1, NT_TILES, s01, DPAS_FN, POST_MACRO) \
                    SLMN_STEP_TILE_ONE(2, NT_TILES, s02, DPAS_FN, POST_MACRO) \
                    SLMN_STEP_TILE_ONE(3, NT_TILES, s03, DPAS_FN, POST_MACRO) \
                    SLMN_STEP_TILE_ONE(4, NT_TILES, s04, DPAS_FN, POST_MACRO) \
                    SLMN_STEP_TILE_ONE(5, NT_TILES, s05, DPAS_FN, POST_MACRO) \
                    SLMN_STEP_TILE_ONE(6, NT_TILES, s06, DPAS_FN, POST_MACRO) \
                    SLMN_STEP_TILE_ONE(7, NT_TILES, s07, DPAS_FN, POST_MACRO) \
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

DEFINE_Q_SLMN(q4_1, 16, 2, 16, 256, (size_t)nb * 128, (size_t)nb * 16, SLMN_LOAD_Q4_1, intel_sub_group_i8_u8_matrix_mad_k32, SLMN_POST_DSIG, uint8, 1)
DEFINE_Q_SLMN(q4_1, 32, 4,  8, 256, (size_t)nb * 128, (size_t)nb * 16, SLMN_LOAD_Q4_1, intel_sub_group_i8_u8_matrix_mad_k32, SLMN_POST_DSIG, uint8, 1)
DEFINE_Q_SLMN(q4_1, 64, 8,  8, 512, (size_t)nb * 128, (size_t)nb * 16, SLMN_LOAD_Q4_1, intel_sub_group_i8_u8_matrix_mad_k32, SLMN_POST_DSIG, uint8, 1)

DEFINE_Q_SLMN(q5_k, 16, 2, 16, 256, (size_t)nb * 160, (size_t)nb * 10, SLMN_LOAD_Q5_K, intel_sub_group_i8_u8_matrix_mad_k32, SLMN_POST_DSIG, uint8, 1)
DEFINE_Q_SLMN(q5_k, 32, 4,  8, 256, (size_t)nb * 160, (size_t)nb * 10, SLMN_LOAD_Q5_K, intel_sub_group_i8_u8_matrix_mad_k32, SLMN_POST_DSIG, uint8, 1)
DEFINE_Q_SLMN(q5_k, 64, 8,  8, 512, (size_t)nb * 160, (size_t)nb * 10, SLMN_LOAD_Q5_K, intel_sub_group_i8_u8_matrix_mad_k32, SLMN_POST_DSIG, uint8, 1)

DEFINE_Q_SLMN(q8_0, 16, 2, 16, 256, (size_t)nb * 256, (size_t)nb *  8, SLMN_LOAD_Q8_0, intel_sub_group_i8_i8_matrix_mad_k32, SLMN_POST_NODSIG, int8, 0)
DEFINE_Q_SLMN(q8_0, 32, 4,  8, 256, (size_t)nb * 256, (size_t)nb *  8, SLMN_LOAD_Q8_0, intel_sub_group_i8_i8_matrix_mad_k32, SLMN_POST_NODSIG, int8, 0)
DEFINE_Q_SLMN(q8_0, 64, 8,  8, 512, (size_t)nb * 256, (size_t)nb *  8, SLMN_LOAD_Q8_0, intel_sub_group_i8_i8_matrix_mad_k32, SLMN_POST_NODSIG, int8, 0)

/* Subgroup-per-row Gated Delta Net recurrence for prefill & decode.
 * For S == 128: each subgroup owns 1 row `r = r_base + sg_id`, keeps all S=128
 * state elements in registers across 8-token SLM-buffered chunks.
 * Falls back cleanly to single-token reduction loop when S != 128. */

/* Q4_0 x FP16 XMX kernel: local_size = 128 (16 subgroups), 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();       /* 0..15 */
    const int lane  = get_sub_group_local_id(); /* 0..7 */
    const int lid   = sg_id * 8 + lane;         /* 0..127 */
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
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

#define F16_Q_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define F16_Q_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b((((pk0) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(((((pk0) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    int8 bf1_lo = unpack_s8x16_to_f16_b((((pk1) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    int8 bf1_hi = unpack_s8x16_to_f16_b(((((pk1) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    F16_Q_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_Q_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) F16_Q_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) F16_Q_STEP2(bi, 3, s03, s13);
                    if (nt_tiles > 4) F16_Q_STEP2(bi, 4, s04, s14);
                    if (nt_tiles > 5) F16_Q_STEP2(bi, 5, s05, s15);
                    if (nt_tiles > 6) F16_Q_STEP2(bi, 6, s06, s16);
                    if (nt_tiles > 7) F16_Q_STEP2(bi, 7, s07, s17);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b((((pk0) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(((((pk0) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    F16_Q_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_Q_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) F16_Q_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) F16_Q_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) F16_Q_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) F16_Q_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) F16_Q_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) F16_Q_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_Q_STEP2
#undef F16_Q_STEP1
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

/* Q4_1 x FP16 XMX kernel: local_size = 128 (16 subgroups), 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint  slm_a_lo[4][512];
    __local uint  slm_a_hi[4][512];
    __local float slm_asum[4][64];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 16;
    __global const half *dp1 = dp0 + (size_t)nb * 16;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F16_Q41_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
    (a1) = fma(_d1, ws1, fma(_as, wm1, (a1))); \
} while (0)

#define F16_Q41_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                uint8 lo_u = vload8(0, ap);
                uint8 hi_u = vload8(0, ap + 8);
                vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = sum_f16x32_pair(lo_u, hi_u);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 bf1_lo = unpack_u8x16_to_f16_b(pk1 & 0x0f0f0f0fu);
                    int8 bf1_hi = unpack_u8x16_to_f16_b((pk1 >> 4) & 0x0f0f0f0fu);
                    F16_Q41_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_Q41_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) F16_Q41_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) F16_Q41_STEP2(bi, 3, s03, s13);
                    if (nt_tiles > 4) F16_Q41_STEP2(bi, 4, s04, s14);
                    if (nt_tiles > 5) F16_Q41_STEP2(bi, 5, s05, s15);
                    if (nt_tiles > 6) F16_Q41_STEP2(bi, 6, s06, s16);
                    if (nt_tiles > 7) F16_Q41_STEP2(bi, 7, s07, s17);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    F16_Q41_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_Q41_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) F16_Q41_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) F16_Q41_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) F16_Q41_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) F16_Q41_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) F16_Q41_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) F16_Q41_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_Q41_STEP2
#undef F16_Q41_STEP1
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

/* Low-batch Q4_1 x FP16 XMX kernel (n_tok <= 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_f16_xmx_slm8(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint  slm_a_lo[4][64];
    __local uint  slm_a_hi[4][64];
    __local float slm_asum[4][8];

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

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                uint8 lo_u = vload8(0, ap);
                uint8 hi_u = vload8(0, ap + 8);
                vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][tm] = sum_f16x32_pair(lo_u, hi_u);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][tm] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 bf1_lo = unpack_u8x16_to_f16_b(pk1 & 0x0f0f0f0fu);
                    int8 bf1_hi = unpack_u8x16_to_f16_b((pk1 >> 4) & 0x0f0f0f0fu);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _as = vload8(0, &slm_asum[bi][0]);
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1);
                    s0 = fma(_d0, ws0, fma(_as, wm0, s0));
                    s1 = fma(_d1, ws1, fma(_as, wm1, s1));
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _as = vload8(0, &slm_asum[bi][0]);
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    s0 = fma(_d0, ws0, fma(_as, wm0, s0));
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Mid-batch Q4_1 x FP16 XMX kernel (n_tok = 9..16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_f16_xmx_slm16(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint  slm_a_lo[4][128];
    __local uint  slm_a_hi[4][128];
    __local float slm_asum[4][16];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 16;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 16 ? n_tok - tb : 16;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 16;
    __global const half *dp1 = dp0 + (size_t)nb * 16;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

#define F16_Q41_16_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
    (a1) = fma(_d1, ws1, fma(_as, wm1, (a1))); \
} while (0)

#define F16_Q41_16_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                uint8 lo_u = vload8(0, ap);
                uint8 hi_u = vload8(0, ap + 8);
                vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = sum_f16x32_pair(lo_u, hi_u);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 bf1_lo = unpack_u8x16_to_f16_b(pk1 & 0x0f0f0f0fu);
                    int8 bf1_hi = unpack_u8x16_to_f16_b((pk1 >> 4) & 0x0f0f0f0fu);
                    F16_Q41_16_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_Q41_16_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    F16_Q41_16_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_Q41_16_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_Q41_16_STEP2
#undef F16_Q41_16_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q5_k_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint  slm_a_lo[4][512];
    __local uint  slm_a_hi[4][512];
    __local float slm_asum[4][64];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;
    const int nb_k = nb >> 3;

    __global const uint   *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 160);
    __global const uint   *wp1 = wp0 + (size_t)nb * 40;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb_k * 80;
    __global const ushort *dp1 = dp0 + (size_t)nb_k * 80;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F16_Q5K_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, fma(_as, -wm0, (a0))); \
    (a1) = fma(_d1, ws1, fma(_as, -wm1, (a1))); \
} while (0)

#define F16_Q5K_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, fma(_as, -wm0, (a0))); \
} while (0)

    for (int kb = 0; kb < nb_k; kb++) {
        float d0 = 0.0f, dm0 = 0.0f, d1 = 0.0f, dm1 = 0.0f;
        if (valid_g0) {
            d0  = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80));
            dm0 = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80 + 8));
            if (valid_g1) {
                d1  = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80));
                dm1 = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80 + 8));
            }
        }
        for (int half_sb = 0; half_sb < 2; half_sb++) {
            const int b0 = kb * 8 + half_sb * 4;
            for (int idx = lid; idx < 256; idx += 128) {
                int bi = idx & 3, ti = idx >> 2;
                int tile = ti >> 3, tm = ti & 7;
                int qoff = (tile << 6) | (tm << 3);
                if (ti < nbt) {
                    __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                    uint8 lo_u = vload8(0, ap);
                    uint8 hi_u = vload8(0, ap + 8);
                    vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                    vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
                    slm_asum[bi][ti] = sum_f16x32_pair(lo_u, hi_u);
                } else {
                    vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                    vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                    slm_asum[bi][ti] = 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (valid_g0) {
                for (int bi = 0; bi < 4; bi++) {
                    const int sb = half_sb * 4 + bi;
                    const int b  = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 40);
                    uint  qh0 = intel_sub_group_block_read(wp0 + (size_t)b * 40 + 32);
                    uint4 m4l0 = (uint4)(qh0 & 0xFu, (qh0 >> 4) & 0xFu, (qh0 >> 8) & 0xFu, (qh0 >> 12) & 0xFu);
                    uint4 m4h0 = (uint4)((qh0 >> 16) & 0xFu, (qh0 >> 20) & 0xFu, (qh0 >> 24) & 0xFu, (qh0 >> 28) & 0xFu);
                    int8 bf0_lo = unpack_u8x16_to_f16_b((pk0 & 0x0f0f0f0fu) | ((m4l0 * 0x02040810u) & 0x10101010u));
                    int8 bf0_hi = unpack_u8x16_to_f16_b(((pk0 >> 4) & 0x0f0f0f0fu) | ((m4h0 * 0x02040810u) & 0x10101010u));
                    ushort scm0 = intel_sub_group_block_read_us(dp0 + (size_t)kb * 80 + 16 + sb * 8);
                    float ws0 = d0 * (float)(scm0 & 0xFFu);
                    float wm0 = dm0 * (float)(scm0 >> 8);
                    if (valid_g1) {
                        uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 40);
                        uint  qh1 = intel_sub_group_block_read(wp1 + (size_t)b * 40 + 32);
                        uint4 m4l1 = (uint4)(qh1 & 0xFu, (qh1 >> 4) & 0xFu, (qh1 >> 8) & 0xFu, (qh1 >> 12) & 0xFu);
                        uint4 m4h1 = (uint4)((qh1 >> 16) & 0xFu, (qh1 >> 20) & 0xFu, (qh1 >> 24) & 0xFu, (qh1 >> 28) & 0xFu);
                        int8 bf1_lo = unpack_u8x16_to_f16_b((pk1 & 0x0f0f0f0fu) | ((m4l1 * 0x02040810u) & 0x10101010u));
                        int8 bf1_hi = unpack_u8x16_to_f16_b(((pk1 >> 4) & 0x0f0f0f0fu) | ((m4h1 * 0x02040810u) & 0x10101010u));
                        ushort scm1 = intel_sub_group_block_read_us(dp1 + (size_t)kb * 80 + 16 + sb * 8);
                        float ws1 = d1 * (float)(scm1 & 0xFFu);
                        float wm1 = dm1 * (float)(scm1 >> 8);
                        F16_Q5K_STEP2(bi, 0, s00, s10);
                        if (nt_tiles > 1) F16_Q5K_STEP2(bi, 1, s01, s11);
                        if (nt_tiles > 2) F16_Q5K_STEP2(bi, 2, s02, s12);
                        if (nt_tiles > 3) F16_Q5K_STEP2(bi, 3, s03, s13);
                        if (nt_tiles > 4) F16_Q5K_STEP2(bi, 4, s04, s14);
                        if (nt_tiles > 5) F16_Q5K_STEP2(bi, 5, s05, s15);
                        if (nt_tiles > 6) F16_Q5K_STEP2(bi, 6, s06, s16);
                        if (nt_tiles > 7) F16_Q5K_STEP2(bi, 7, s07, s17);
                    } else {
                        F16_Q5K_STEP1(bi, 0, s00);
                        if (nt_tiles > 1) F16_Q5K_STEP1(bi, 1, s01);
                        if (nt_tiles > 2) F16_Q5K_STEP1(bi, 2, s02);
                        if (nt_tiles > 3) F16_Q5K_STEP1(bi, 3, s03);
                        if (nt_tiles > 4) F16_Q5K_STEP1(bi, 4, s04);
                        if (nt_tiles > 5) F16_Q5K_STEP1(bi, 5, s05);
                        if (nt_tiles > 6) F16_Q5K_STEP1(bi, 6, s06);
                        if (nt_tiles > 7) F16_Q5K_STEP1(bi, 7, s07);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
#undef F16_Q5K_STEP2
#undef F16_Q5K_STEP1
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


__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q6_k_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;
    const int nb_k = nb >> 3;

    __global const uint   *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);
    __global const uint   *wp1 = wp0 + (size_t)nb * 64;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb_k * 72;
    __global const ushort *dp1 = dp0 + (size_t)nb_k * 72;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F16_Q6K_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0l = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d0h = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f); \
    float8 _d1l = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    float8 _d1h = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (float8)0.0f); \
    (a0) = fma(_d0l, ws0_lo, fma(_d0h, ws0_hi, (a0))); \
    (a1) = fma(_d1l, ws1_lo, fma(_d1h, ws1_hi, (a1))); \
} while (0)

#define F16_Q6K_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0l = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d0h = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f); \
    (a0) = fma(_d0l, ws0_lo, fma(_d0h, ws0_hi, (a0))); \
} while (0)

    for (int kb = 0; kb < nb_k; kb++) {
        float d0 = 0.0f, d1 = 0.0f;
        if (valid_g0) {
            d0 = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 72));
            if (valid_g1) d1 = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 72));
        }
        for (int half_sb = 0; half_sb < 2; half_sb++) {
            const int b0 = kb * 8 + half_sb * 4;
            for (int idx = lid; idx < 256; idx += 128) {
                int bi = idx & 3, ti = idx >> 2;
                int tile = ti >> 3, tm = ti & 7;
                int qoff = (tile << 6) | (tm << 3);
                if (ti < nbt) {
                    __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                    vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                    vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
                } else {
                    vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                    vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (valid_g0) {
                for (int bi = 0; bi < 4; bi++) {
                    const int sb = half_sb * 4 + bi;
                    const int b  = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    ushort scm0 = intel_sub_group_block_read_us(dp0 + (size_t)kb * 72 + 8 + sb * 8);
                    float ws0_lo = d0 * (float)(char)(scm0 & 0xFFu);
                    float ws0_hi = d0 * (float)(char)(scm0 >> 8);
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    if (valid_g1) {
                        uint4 lo1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64);
                        uint4 hi1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64 + 32);
                        ushort scm1 = intel_sub_group_block_read_us(dp1 + (size_t)kb * 72 + 8 + sb * 8);
                        float ws1_lo = d1 * (float)(char)(scm1 & 0xFFu);
                        float ws1_hi = d1 * (float)(char)(scm1 >> 8);
                        int8 bf1_lo = unpack_s8x16_to_f16_b(lo1);
                        int8 bf1_hi = unpack_s8x16_to_f16_b(hi1);
                        F16_Q6K_STEP2(bi, 0, s00, s10);
                        if (nt_tiles > 1) F16_Q6K_STEP2(bi, 1, s01, s11);
                        if (nt_tiles > 2) F16_Q6K_STEP2(bi, 2, s02, s12);
                        if (nt_tiles > 3) F16_Q6K_STEP2(bi, 3, s03, s13);
                        if (nt_tiles > 4) F16_Q6K_STEP2(bi, 4, s04, s14);
                        if (nt_tiles > 5) F16_Q6K_STEP2(bi, 5, s05, s15);
                        if (nt_tiles > 6) F16_Q6K_STEP2(bi, 6, s06, s16);
                        if (nt_tiles > 7) F16_Q6K_STEP2(bi, 7, s07, s17);
                    } else {
                        F16_Q6K_STEP1(bi, 0, s00);
                        if (nt_tiles > 1) F16_Q6K_STEP1(bi, 1, s01);
                        if (nt_tiles > 2) F16_Q6K_STEP1(bi, 2, s02);
                        if (nt_tiles > 3) F16_Q6K_STEP1(bi, 3, s03);
                        if (nt_tiles > 4) F16_Q6K_STEP1(bi, 4, s04);
                        if (nt_tiles > 5) F16_Q6K_STEP1(bi, 5, s05);
                        if (nt_tiles > 6) F16_Q6K_STEP1(bi, 6, s06);
                        if (nt_tiles > 7) F16_Q6K_STEP1(bi, 7, s07);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
#undef F16_Q6K_STEP2
#undef F16_Q6K_STEP1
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

/* Q8_0 x FP16 XMX kernel: local_size = 128 (16 subgroups), 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q8_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);
    __global const uint *wp1 = wp0 + (size_t)nb * 64;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F16_Q8_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define F16_Q8_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    uint4 lo1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64);
                    uint4 hi1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    int8 bf1_lo = unpack_s8x16_to_f16_b(lo1);
                    int8 bf1_hi = unpack_s8x16_to_f16_b(hi1);
                    F16_Q8_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_Q8_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) F16_Q8_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) F16_Q8_STEP2(bi, 3, s03, s13);
                    if (nt_tiles > 4) F16_Q8_STEP2(bi, 4, s04, s14);
                    if (nt_tiles > 5) F16_Q8_STEP2(bi, 5, s05, s15);
                    if (nt_tiles > 6) F16_Q8_STEP2(bi, 6, s06, s16);
                    if (nt_tiles > 7) F16_Q8_STEP2(bi, 7, s07, s17);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    F16_Q8_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_Q8_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) F16_Q8_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) F16_Q8_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) F16_Q8_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) F16_Q8_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) F16_Q8_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) F16_Q8_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_Q8_STEP2
#undef F16_Q8_STEP1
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

/* Low-batch Q8_0 x FP16 XMX kernel (n_tok <= 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q8_f16_xmx_slm8(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][64];
    __local uint slm_a_hi[4][64];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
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

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    uint4 lo1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64);
                    uint4 hi1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    int8 bf1_lo = unpack_s8x16_to_f16_b(lo1);
                    int8 bf1_hi = unpack_s8x16_to_f16_b(hi1);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1);
                    s0 = fma(_d0, ws0, s0);
                    s1 = fma(_d1, ws1, s1);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    s0 = fma(_d0, ws0, s0);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Mid-batch Q8_0 x FP16 XMX kernel (n_tok = 9..16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q8_f16_xmx_slm16(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][128];
    __local uint slm_a_hi[4][128];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 16;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 16 ? n_tok - tb : 16;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);
    __global const uint *wp1 = wp0 + (size_t)nb * 64;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

#define F16_Q8_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define F16_Q8_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    uint4 lo1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64);
                    uint4 hi1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    int8 bf1_lo = unpack_s8x16_to_f16_b(lo1);
                    int8 bf1_hi = unpack_s8x16_to_f16_b(hi1);
                    F16_Q8_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_Q8_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    F16_Q8_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_Q8_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_Q8_STEP2
#undef F16_Q8_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}


/* BF16 x FP16 XMX kernel: local_size = 128 (16 subgroups), 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_bf16_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];

    SELECT_TASK((int)get_group_id(0));
    (void)wd;

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    const size_t k_stride = (size_t)nb * 32;
    __global const ushort *wr0 = (__global const ushort *)wqs + (size_t)(g0 * 8 + lane) * k_stride;
    __global const ushort *wr1 = wr0 + 8 * k_stride;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F16_BF16_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    (a0) = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (a0)); \
    (a1) = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (a1)); \
    (a0) = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (a0)); \
    (a1) = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (a1)); \
} while (0)

#define F16_BF16_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    (a0) = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (a0)); \
    (a0) = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const size_t k = (size_t)(b0 + bi) * 32;
                    int8 bf0_lo = unpack_bf16x16_to_f16_b(wr0 + k);
                    int8 bf0_hi = unpack_bf16x16_to_f16_b(wr0 + k + 16);
                    int8 bf1_lo = unpack_bf16x16_to_f16_b(wr1 + k);
                    int8 bf1_hi = unpack_bf16x16_to_f16_b(wr1 + k + 16);
                    F16_BF16_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_BF16_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) F16_BF16_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) F16_BF16_STEP2(bi, 3, s03, s13);
                    if (nt_tiles > 4) F16_BF16_STEP2(bi, 4, s04, s14);
                    if (nt_tiles > 5) F16_BF16_STEP2(bi, 5, s05, s15);
                    if (nt_tiles > 6) F16_BF16_STEP2(bi, 6, s06, s16);
                    if (nt_tiles > 7) F16_BF16_STEP2(bi, 7, s07, s17);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const size_t k = (size_t)(b0 + bi) * 32;
                    int8 bf0_lo = unpack_bf16x16_to_f16_b(wr0 + k);
                    int8 bf0_hi = unpack_bf16x16_to_f16_b(wr0 + k + 16);
                    F16_BF16_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_BF16_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) F16_BF16_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) F16_BF16_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) F16_BF16_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) F16_BF16_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) F16_BF16_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) F16_BF16_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_BF16_STEP2
#undef F16_BF16_STEP1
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

/* Low-batch BF16 x FP16 XMX kernel (n_tok <= 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_bf16_f16_xmx_slm8(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][64];
    __local uint slm_a_hi[4][64];

    SELECT_TASK((int)get_group_id(0));
    (void)wd;

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 4 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 8;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;

    const size_t k_stride = (size_t)nb * 32;
    __global const ushort *wr0 = (__global const ushort *)wqs + (size_t)(g0 * 8 + lane) * k_stride;
    __global const ushort *wr1 = wr0 + 8 * k_stride;

    float8 s0 = 0.0f, s1 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const size_t k = (size_t)(b0 + bi) * 32;
                    int8 bf0_lo = unpack_bf16x16_to_f16_b(wr0 + k);
                    int8 bf0_hi = unpack_bf16x16_to_f16_b(wr0 + k + 16);
                    int8 bf1_lo = unpack_bf16x16_to_f16_b(wr1 + k);
                    int8 bf1_hi = unpack_bf16x16_to_f16_b(wr1 + k + 16);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    s0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, s0);
                    s1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, s1);
                    s0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, s0);
                    s1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, s1);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const size_t k = (size_t)(b0 + bi) * 32;
                    int8 bf0_lo = unpack_bf16x16_to_f16_b(wr0 + k);
                    int8 bf0_hi = unpack_bf16x16_to_f16_b(wr0 + k + 16);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    s0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, s0);
                    s0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, s0);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Mid-batch BF16 x FP16 XMX kernel (n_tok = 9..16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_bf16_f16_xmx_slm16(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][128];
    __local uint slm_a_hi[4][128];

    SELECT_TASK((int)get_group_id(0));
    (void)wd;

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 16;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 16 ? n_tok - tb : 16;
    const int nt_tiles = (nbt + 7) >> 3;

    const size_t k_stride = (size_t)nb * 32;
    __global const ushort *wr0 = (__global const ushort *)wqs + (size_t)(g0 * 8 + lane) * k_stride;
    __global const ushort *wr1 = wr0 + 8 * k_stride;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

#define F16_BF16_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    (a0) = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (a0)); \
    (a1) = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (a1)); \
    (a0) = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (a0)); \
    (a1) = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (a1)); \
} while (0)

#define F16_BF16_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    (a0) = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (a0)); \
    (a0) = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const size_t k = (size_t)(b0 + bi) * 32;
                    int8 bf0_lo = unpack_bf16x16_to_f16_b(wr0 + k);
                    int8 bf0_hi = unpack_bf16x16_to_f16_b(wr0 + k + 16);
                    int8 bf1_lo = unpack_bf16x16_to_f16_b(wr1 + k);
                    int8 bf1_hi = unpack_bf16x16_to_f16_b(wr1 + k + 16);
                    F16_BF16_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_BF16_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const size_t k = (size_t)(b0 + bi) * 32;
                    int8 bf0_lo = unpack_bf16x16_to_f16_b(wr0 + k);
                    int8 bf0_hi = unpack_bf16x16_to_f16_b(wr0 + k + 16);
                    F16_BF16_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_BF16_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_BF16_STEP2
#undef F16_BF16_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}

/* Fused Q4_0 Gate + Up + Act -> FP16 output: local_size = 128 (16 subgroups), 128 cols x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_f16_gate_up_act_slm64(
    __global const uchar *wqs_gate, __global const half *wd_gate,
    __global const uchar *wqs_up,   __global const half *wd_up,
    __global const half * restrict A,
    __global half * restrict dst_f16,
    int ld_dst, int ld_a, int n_tok, int nb, int FF, int act_type)
{
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];

    const int wg_t = (int)get_group_id(0);
    const int wg_r = (int)get_group_id(1);

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = wg_r * 16 + sg_id;
    const int tb    = wg_t * 64;
    const int valid_g0 = (g0 * 8 < FF);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wpg = (__global const uint *)(wqs_gate + (size_t)g0 * nb * 128);
    __global const half *dpg = wd_gate + (size_t)g0 * nb * 8;
    __global const uint *wpu = (__global const uint *)(wqs_up   + (size_t)g0 * nb * 128);
    __global const half *dpu = wd_up   + (size_t)g0 * nb * 8;

    float8 sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f, sg4 = 0.0f, sg5 = 0.0f, sg6 = 0.0f, sg7 = 0.0f;
    float8 su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f, su4 = 0.0f, su5 = 0.0f, su6 = 0.0f, su7 = 0.0f;

#define F16_GU_STEP(bi_idx, t_idx, ag, au) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _dg = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bfg_lo, (float8)0.0f); \
    float8 _du = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bfu_lo, (float8)0.0f); \
    _dg = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bfg_hi, _dg); \
    _du = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bfu_hi, _du); \
    (ag) = fma(_dg, wsg, (ag)); \
    (au) = fma(_du, wsu, (au)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 pkg = intel_sub_group_block_read4(wpg + (size_t)b * 32);
                uint4 pku = intel_sub_group_block_read4(wpu + (size_t)b * 32);
                float wsg = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpg + (size_t)b * 8)));
                float wsu = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpu + (size_t)b * 8)));
                int8 bfg_lo = unpack_s8x16_to_f16_b((((pkg) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                int8 bfg_hi = unpack_s8x16_to_f16_b(((((pkg) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                int8 bfu_lo = unpack_s8x16_to_f16_b((((pku) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                int8 bfu_hi = unpack_s8x16_to_f16_b(((((pku) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                F16_GU_STEP(bi, 0, sg0, su0);
                if (nt_tiles > 1) F16_GU_STEP(bi, 1, sg1, su1);
                if (nt_tiles > 2) F16_GU_STEP(bi, 2, sg2, su2);
                if (nt_tiles > 3) F16_GU_STEP(bi, 3, sg3, su3);
                if (nt_tiles > 4) F16_GU_STEP(bi, 4, sg4, su4);
                if (nt_tiles > 5) F16_GU_STEP(bi, 5, sg5, su5);
                if (nt_tiles > 6) F16_GU_STEP(bi, 6, sg6, su6);
                if (nt_tiles > 7) F16_GU_STEP(bi, 7, sg7, su7);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_GU_STEP

    const int col_global = g0 * 8 + lane;
    if (col_global >= FF) return;

#define WRITE_GU_F16_TILE8(t_base, vg, vu) do { \
    if ((t_base) < nbt) { \
        float8 _act = act_mul8((vg), (vu), act_type); \
        float _a[8] = { _act.s0, _act.s1, _act.s2, _act.s3, _act.s4, _act.s5, _act.s6, _act.s7 }; \
        for (int m = 0; m < 8 && (t_base) + m < nbt; m++) { \
            dst_f16[(size_t)(tb + (t_base) + m) * ld_dst + col_global] = (half)_a[m]; \
        } \
    } \
} while (0)

    WRITE_GU_F16_TILE8( 0, sg0, su0);
    if (nt_tiles > 1) WRITE_GU_F16_TILE8( 8, sg1, su1);
    if (nt_tiles > 2) WRITE_GU_F16_TILE8(16, sg2, su2);
    if (nt_tiles > 3) WRITE_GU_F16_TILE8(24, sg3, su3);
    if (nt_tiles > 4) WRITE_GU_F16_TILE8(32, sg4, su4);
    if (nt_tiles > 5) WRITE_GU_F16_TILE8(40, sg5, su5);
    if (nt_tiles > 6) WRITE_GU_F16_TILE8(48, sg6, su6);
    if (nt_tiles > 7) WRITE_GU_F16_TILE8(56, sg7, su7);
#undef WRITE_GU_F16_TILE8
}

/* =========================================================================
 * 2D SLM-staged fused gate+up+act -> FP16 (Q4_0 / Q8_0 weights).
 *
 * WG = 16 subgroups (SIMD8) arranged as 4 (token) x 4 (column). Tile = 32 cols
 * x 64 tokens. Subgroup (mi, ni) owns column tile ni (8 cols) and token tiles
 * 2*mi, 2*mi+1 -> only 4 float8 accumulators (gate/up x 2 token tiles).
 * Per K-iteration of 4 blocks, A (activations) and the unpacked F16 B
 * fragments for gate+up are staged in SLM; subgroup (mi, ni) unpacks block
 * `mi` of column tile `ni`, so each weight block is unpacked exactly once per
 * WG and shared by the 4 token subgroups.
 * ========================================================================= */
inline void gu2d_ld_q4(__global const uint *wp, int b, int8 *lo, int8 *hi) {
    uint4 pk = intel_sub_group_block_read4(wp + (size_t)b * 32);
    *lo = unpack_s8x16_to_f16_b((((pk) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
    *hi = unpack_s8x16_to_f16_b(((((pk) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
}
inline void gu2d_ld_q8(__global const uint *wp, int b, int8 *lo, int8 *hi) {
    *lo = unpack_s8x16_to_f16_b(intel_sub_group_block_read4(wp + (size_t)b * 64));
    *hi = unpack_s8x16_to_f16_b(intel_sub_group_block_read4(wp + (size_t)b * 64 + 32));
}

/* Tile shape (keep in sync with GU2D_* in gpu.c): MSG token subgroups x NSG column subgroups
 * (8 cols each), TT 8-token tiles per subgroup -> WG tile = 8*NSG cols x 8*MSG*TT tokens. */
#ifndef GU2D_MSG
#define GU2D_MSG 2
#endif
#ifndef GU2D_TT
#define GU2D_TT  4
#endif
#define GU2D_NSG (16 / GU2D_MSG)
#define GU2D_TOKW (8 * GU2D_MSG * GU2D_TT)

#define GU2D_KERNEL(NAME, LDB, WGRP_UINTS) \
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void NAME( \
    __global const uchar *wqs_gate, __global const half *wd_gate, \
    __global const uchar *wqs_up,   __global const half *wd_up, \
    __global const half * restrict A, \
    __global half * restrict dst_f16, \
    int ld_dst, int ld_a, int n_tok, int nb, int FF, int act_type) \
{ \
    __local uint slm_a[2][4][GU2D_MSG * GU2D_TT * 64]; \
    __local uint slm_b[4][GU2D_NSG][4][64]; \
    __local float slm_ws[4][GU2D_NSG][2][8]; \
    const int tb = (int)get_group_id(0) * GU2D_TOKW; \
    const int cb = (int)get_group_id(1) * GU2D_NSG; /* first column tile (8 cols) */ \
    const int sg_id = get_sub_group_id(); \
    const int lane  = get_sub_group_local_id(); \
    const int lid   = sg_id * 8 + lane; \
    const int mi = sg_id / GU2D_NSG, ni = sg_id % GU2D_NSG; \
    const int g0 = cb + ni; \
    const int valid_g = (g0 * 8 < FF); \
    const int nbt = n_tok - tb < GU2D_TOKW ? n_tok - tb : GU2D_TOKW; \
    const int my_t0 = mi * GU2D_TT; \
    const int n_my = ((nbt + 7) >> 3) - my_t0 < GU2D_TT ? ((nbt + 7) >> 3) - my_t0 : GU2D_TT; \
    __global const uint *wpg = (__global const uint *)(wqs_gate + (size_t)g0 * nb * (WGRP_UINTS) * 4); \
    __global const half *dpg = wd_gate + (size_t)g0 * nb * 8; \
    __global const uint *wpu = (__global const uint *)(wqs_up   + (size_t)g0 * nb * (WGRP_UINTS) * 4); \
    __global const half *dpu = wd_up   + (size_t)g0 * nb * 8; \
    float8 ag[GU2D_TT], au[GU2D_TT]; \
    _Pragma("unroll") for (int t = 0; t < GU2D_TT; t++) { ag[t] = 0.0f; au[t] = 0.0f; } \
    for (int b0 = 0; b0 < nb; b0 += 4) { \
        const int bk = nb - b0 < 4 ? nb - b0 : 4; \
        for (int idx = lid; idx < GU2D_TOKW * 4; idx += 128) { \
            int bi = idx & 3, ti = idx >> 2; \
            int qoff = ((ti >> 3) << 6) | ((ti & 7) << 3); \
            if (bi < bk) { \
                uint8 lo = (uint8)0, hi = (uint8)0; \
                if (ti < nbt) { \
                    __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32); \
                    lo = vload8(0, ap); hi = vload8(0, ap + 8); \
                } \
                vstore8(lo, 0, &slm_a[0][bi][qoff]); \
                vstore8(hi, 0, &slm_a[1][bi][qoff]); \
            } \
        } \
        if (valid_g) { \
            for (int bi = mi; bi < bk; bi += GU2D_MSG) { \
                const int b = b0 + bi; \
                int8 gl, gh, ul, uh; \
                LDB(wpg, b, &gl, &gh); \
                LDB(wpu, b, &ul, &uh); \
                intel_sub_group_block_write8(&slm_b[bi][ni][0][0], as_uint8(gl)); \
                intel_sub_group_block_write8(&slm_b[bi][ni][1][0], as_uint8(gh)); \
                intel_sub_group_block_write8(&slm_b[bi][ni][2][0], as_uint8(ul)); \
                intel_sub_group_block_write8(&slm_b[bi][ni][3][0], as_uint8(uh)); \
                slm_ws[bi][ni][0][lane] = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpg + (size_t)b * 8))); \
                slm_ws[bi][ni][1][lane] = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpu + (size_t)b * 8))); \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (valid_g && n_my > 0) { \
            for (int bi = 0; bi < bk; bi++) { \
                int8 gl = as_int8(intel_sub_group_block_read8(&slm_b[bi][ni][0][0])); \
                int8 gh = as_int8(intel_sub_group_block_read8(&slm_b[bi][ni][1][0])); \
                int8 ul = as_int8(intel_sub_group_block_read8(&slm_b[bi][ni][2][0])); \
                int8 uh = as_int8(intel_sub_group_block_read8(&slm_b[bi][ni][3][0])); \
                float wsg = slm_ws[bi][ni][0][lane], wsu = slm_ws[bi][ni][1][lane]; \
                _Pragma("unroll") for (int t = 0; t < GU2D_TT; t++) { \
                    if (t < n_my) { \
                        int8 al = as_int8(intel_sub_group_block_read8(&slm_a[0][bi][(my_t0 + t) << 6])); \
                        int8 ah = as_int8(intel_sub_group_block_read8(&slm_a[1][bi][(my_t0 + t) << 6])); \
                        float8 dg = intel_sub_group_f16_f16_matrix_mad_k16(al, gl, (float8)0.0f); \
                        float8 du = intel_sub_group_f16_f16_matrix_mad_k16(al, ul, (float8)0.0f); \
                        dg = intel_sub_group_f16_f16_matrix_mad_k16(ah, gh, dg); \
                        du = intel_sub_group_f16_f16_matrix_mad_k16(ah, uh, du); \
                        ag[t] = fma(dg, wsg, ag[t]); au[t] = fma(du, wsu, au[t]); \
                    } \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    const int col = g0 * 8 + lane; \
    if (col >= FF) return; \
    _Pragma("unroll") for (int t = 0; t < GU2D_TT; t++) { \
        if (t < n_my) { \
            float8 act = act_mul8(ag[t], au[t], act_type); \
            float av[8] = { act.s0, act.s1, act.s2, act.s3, act.s4, act.s5, act.s6, act.s7 }; \
            const int t0 = (my_t0 + t) * 8; \
            for (int m = 0; m < 8 && t0 + m < nbt; m++) \
                dst_f16[(size_t)(tb + t0 + m) * ld_dst + col] = (half)av[m]; \
        } \
    } \
}

GU2D_KERNEL(gemm_q4_f16_gate_up_act_2d, gu2d_ld_q4, 32)
GU2D_KERNEL(gemm_q8_f16_gate_up_act_2d, gu2d_ld_q8, 64)
#undef GU2D_KERNEL

/* =========================================================================
 * Full-F32 Activation Path (--act-f32):
 *   - Inter-op activations stay in F32 (float) with exact IEEE 1/sqrt norms.
 *   - Quantized-Weight x F32-Activation GEMMs use split-FP16 (a_hi + a_lo,
 *     ~21-bit mantissa) on XMX f16 DPAS with 0 bytes of fp16_b_buf bloat.
 * ========================================================================= */


#define LOAD_F32_SPLIT_SLM(ap_ptr, bi_idx, qoff_idx) do { \
    float8 _f0 = vload8(0, (ap_ptr) +  0), _f1 = vload8(0, (ap_ptr) +  8); \
    float8 _f2 = vload8(0, (ap_ptr) + 16), _f3 = vload8(0, (ap_ptr) + 24); \
    half8 _h0 = convert_half8(_f0), _h1 = convert_half8(_f1); \
    half8 _h2 = convert_half8(_f2), _h3 = convert_half8(_f3); \
    half8 _e0 = convert_half8(_f0 - convert_float8(_h0)); \
    half8 _e1 = convert_half8(_f1 - convert_float8(_h1)); \
    half8 _e2 = convert_half8(_f2 - convert_float8(_h2)); \
    half8 _e3 = convert_half8(_f3 - convert_float8(_h3)); \
    vstore8((uint8)(as_uint4(_h0), as_uint4(_h1)), 0, &slm_ahi_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_h2), as_uint4(_h3)), 0, &slm_ahi_hi[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_e0), as_uint4(_e1)), 0, &slm_alo_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_e2), as_uint4(_e3)), 0, &slm_alo_hi[(bi_idx)][(qoff_idx)]); \
} while (0)

#define LOAD_F32_SPLIT_SLM_SUM(ap_ptr, bi_idx, qoff_idx, ti_idx) do { \
    float8 _f0 = vload8(0, (ap_ptr) +  0), _f1 = vload8(0, (ap_ptr) +  8); \
    float8 _f2 = vload8(0, (ap_ptr) + 16), _f3 = vload8(0, (ap_ptr) + 24); \
    float8 _fs = _f0 + _f1 + _f2 + _f3; \
    slm_asum[(bi_idx)][(ti_idx)] = (_fs.s0 + _fs.s1 + _fs.s2 + _fs.s3) + (_fs.s4 + _fs.s5 + _fs.s6 + _fs.s7); \
    half8 _h0 = convert_half8(_f0), _h1 = convert_half8(_f1); \
    half8 _h2 = convert_half8(_f2), _h3 = convert_half8(_f3); \
    half8 _e0 = convert_half8(_f0 - convert_float8(_h0)); \
    half8 _e1 = convert_half8(_f1 - convert_float8(_h1)); \
    half8 _e2 = convert_half8(_f2 - convert_float8(_h2)); \
    half8 _e3 = convert_half8(_f3 - convert_float8(_h3)); \
    vstore8((uint8)(as_uint4(_h0), as_uint4(_h1)), 0, &slm_ahi_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_h2), as_uint4(_h3)), 0, &slm_ahi_hi[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_e0), as_uint4(_e1)), 0, &slm_alo_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_e2), as_uint4(_e3)), 0, &slm_alo_hi[(bi_idx)][(qoff_idx)]); \
} while (0)

#define ZERO_F32_SPLIT_SLM(bi_idx, qoff_idx) do { \
    vstore8((uint8)0, 0, &slm_ahi_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)0, 0, &slm_ahi_hi[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)0, 0, &slm_alo_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)0, 0, &slm_alo_hi[(bi_idx)][(qoff_idx)]); \
} while (0)

/* Q4_0 x F32 (split-FP16 XMX): local_size = 128, 256 rows x 64 tokens per WG, 16 KiB SLM. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_f32_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const float * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_ahi_lo[2][512];
    __local uint slm_ahi_hi[2][512];
    __local uint slm_alo_lo[2][512];
    __local uint slm_alo_hi[2][512];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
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

#define F32_Q_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf1_hi, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf1_lo, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define F32_Q_STEP1(bi_idx, t_idx, a0) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int bk = nb - b0 < 2 ? nb - b0 : 2;
        int bi = lid & 1, ti = lid >> 1;
        int tile = ti >> 3, tm = ti & 7;
        int qoff = (tile << 6) | (tm << 3);
        if (bi < bk && ti < nbt) {
            __global const float *ap = A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32;
            LOAD_F32_SPLIT_SLM(ap, bi, qoff);
        } else if (bi < bk) {
            ZERO_F32_SPLIT_SLM(bi, qoff);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi2 = 0; bi2 < bk; bi2++) {
                    const int b = b0 + bi2;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b((((pk0) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(((((pk0) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    int8 bf1_lo = unpack_s8x16_to_f16_b((((pk1) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    int8 bf1_hi = unpack_s8x16_to_f16_b(((((pk1) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    F32_Q_STEP2(bi2, 0, s00, s10);
                    if (nt_tiles > 1) F32_Q_STEP2(bi2, 1, s01, s11);
                    if (nt_tiles > 2) F32_Q_STEP2(bi2, 2, s02, s12);
                    if (nt_tiles > 3) F32_Q_STEP2(bi2, 3, s03, s13);
                    if (nt_tiles > 4) F32_Q_STEP2(bi2, 4, s04, s14);
                    if (nt_tiles > 5) F32_Q_STEP2(bi2, 5, s05, s15);
                    if (nt_tiles > 6) F32_Q_STEP2(bi2, 6, s06, s16);
                    if (nt_tiles > 7) F32_Q_STEP2(bi2, 7, s07, s17);
                }
            } else {
                for (int bi2 = 0; bi2 < bk; bi2++) {
                    const int b = b0 + bi2;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b((((pk0) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(((((pk0) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                    F32_Q_STEP1(bi2, 0, s00);
                    if (nt_tiles > 1) F32_Q_STEP1(bi2, 1, s01);
                    if (nt_tiles > 2) F32_Q_STEP1(bi2, 2, s02);
                    if (nt_tiles > 3) F32_Q_STEP1(bi2, 3, s03);
                    if (nt_tiles > 4) F32_Q_STEP1(bi2, 4, s04);
                    if (nt_tiles > 5) F32_Q_STEP1(bi2, 5, s05);
                    if (nt_tiles > 6) F32_Q_STEP1(bi2, 6, s06);
                    if (nt_tiles > 7) F32_Q_STEP1(bi2, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F32_Q_STEP2
#undef F32_Q_STEP1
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

/* Q4_1 x F32 (split-FP16 XMX): local_size = 128, 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_f32_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const float * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint  slm_ahi_lo[2][512];
    __local uint  slm_ahi_hi[2][512];
    __local uint  slm_alo_lo[2][512];
    __local uint  slm_alo_hi[2][512];
    __local float slm_asum[2][64];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 16;
    __global const half *dp1 = dp0 + (size_t)nb * 16;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F32_Q41_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf1_hi, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf1_lo, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
    (a1) = fma(_d1, ws1, fma(_as, wm1, (a1))); \
} while (0)

#define F32_Q41_STEP1(bi_idx, t_idx, a0) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int bk = nb - b0 < 2 ? nb - b0 : 2;
        int bi = lid & 1, ti = lid >> 1;
        int tile = ti >> 3, tm = ti & 7;
        int qoff = (tile << 6) | (tm << 3);
        if (bi < bk && ti < nbt) {
            __global const float *ap = A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32;
            LOAD_F32_SPLIT_SLM_SUM(ap, bi, qoff, ti);
        } else if (bi < bk) {
            ZERO_F32_SPLIT_SLM(bi, qoff);
            slm_asum[bi][ti] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi2 = 0; bi2 < bk; bi2++) {
                    const int b = b0 + bi2;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 bf1_lo = unpack_u8x16_to_f16_b(pk1 & 0x0f0f0f0fu);
                    int8 bf1_hi = unpack_u8x16_to_f16_b((pk1 >> 4) & 0x0f0f0f0fu);
                    F32_Q41_STEP2(bi2, 0, s00, s10);
                    if (nt_tiles > 1) F32_Q41_STEP2(bi2, 1, s01, s11);
                    if (nt_tiles > 2) F32_Q41_STEP2(bi2, 2, s02, s12);
                    if (nt_tiles > 3) F32_Q41_STEP2(bi2, 3, s03, s13);
                    if (nt_tiles > 4) F32_Q41_STEP2(bi2, 4, s04, s14);
                    if (nt_tiles > 5) F32_Q41_STEP2(bi2, 5, s05, s15);
                    if (nt_tiles > 6) F32_Q41_STEP2(bi2, 6, s06, s16);
                    if (nt_tiles > 7) F32_Q41_STEP2(bi2, 7, s07, s17);
                }
            } else {
                for (int bi2 = 0; bi2 < bk; bi2++) {
                    const int b = b0 + bi2;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    F32_Q41_STEP1(bi2, 0, s00);
                    if (nt_tiles > 1) F32_Q41_STEP1(bi2, 1, s01);
                    if (nt_tiles > 2) F32_Q41_STEP1(bi2, 2, s02);
                    if (nt_tiles > 3) F32_Q41_STEP1(bi2, 3, s03);
                    if (nt_tiles > 4) F32_Q41_STEP1(bi2, 4, s04);
                    if (nt_tiles > 5) F32_Q41_STEP1(bi2, 5, s05);
                    if (nt_tiles > 6) F32_Q41_STEP1(bi2, 6, s06);
                    if (nt_tiles > 7) F32_Q41_STEP1(bi2, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F32_Q41_STEP2
#undef F32_Q41_STEP1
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

/* Q5_K x F32 (split-FP16 XMX): local_size = 128, 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q5_k_f32_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const float * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint  slm_ahi_lo[2][512];
    __local uint  slm_ahi_hi[2][512];
    __local uint  slm_alo_lo[2][512];
    __local uint  slm_alo_hi[2][512];
    __local float slm_asum[2][64];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;
    const int nb_k = nb >> 3;

    __global const uint   *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 160);
    __global const uint   *wp1 = wp0 + (size_t)nb * 40;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb_k * 80;
    __global const ushort *dp1 = dp0 + (size_t)nb_k * 80;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F32_Q5K_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf1_hi, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf1_lo, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, fma(_as, -wm0, (a0))); \
    (a1) = fma(_d1, ws1, fma(_as, -wm1, (a1))); \
} while (0)

#define F32_Q5K_STEP1(bi_idx, t_idx, a0) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, fma(_as, -wm0, (a0))); \
} while (0)

    for (int kb = 0; kb < nb_k; kb++) {
        float d0 = 0.0f, dm0 = 0.0f, d1 = 0.0f, dm1 = 0.0f;
        if (valid_g0) {
            d0  = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80));
            dm0 = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80 + 8));
            if (valid_g1) {
                d1  = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80));
                dm1 = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80 + 8));
            }
        }
        for (int q_sb = 0; q_sb < 4; q_sb++) {
            const int b0 = kb * 8 + q_sb * 2;
            int bi = lid & 1, ti = lid >> 1;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (ti < nbt) {
                __global const float *ap = A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32;
                LOAD_F32_SPLIT_SLM_SUM(ap, bi, qoff, ti);
            } else {
                ZERO_F32_SPLIT_SLM(bi, qoff);
                slm_asum[bi][ti] = 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (valid_g0) {
                for (int bi2 = 0; bi2 < 2; bi2++) {
                    const int sb = q_sb * 2 + bi2;
                    const int b  = b0 + bi2;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 40);
                    uint  qh0 = intel_sub_group_block_read(wp0 + (size_t)b * 40 + 32);
                    uint4 m4l0 = (uint4)(qh0 & 0xFu, (qh0 >> 4) & 0xFu, (qh0 >> 8) & 0xFu, (qh0 >> 12) & 0xFu);
                    uint4 m4h0 = (uint4)((qh0 >> 16) & 0xFu, (qh0 >> 20) & 0xFu, (qh0 >> 24) & 0xFu, (qh0 >> 28) & 0xFu);
                    int8 bf0_lo = unpack_u8x16_to_f16_b((pk0 & 0x0f0f0f0fu) | ((m4l0 * 0x02040810u) & 0x10101010u));
                    int8 bf0_hi = unpack_u8x16_to_f16_b(((pk0 >> 4) & 0x0f0f0f0fu) | ((m4h0 * 0x02040810u) & 0x10101010u));
                    ushort scm0 = intel_sub_group_block_read_us(dp0 + (size_t)kb * 80 + 16 + sb * 8);
                    float ws0 = d0 * (float)(scm0 & 0xFFu);
                    float wm0 = dm0 * (float)(scm0 >> 8);
                    if (valid_g1) {
                        uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 40);
                        uint  qh1 = intel_sub_group_block_read(wp1 + (size_t)b * 40 + 32);
                        uint4 m4l1 = (uint4)(qh1 & 0xFu, (qh1 >> 4) & 0xFu, (qh1 >> 8) & 0xFu, (qh1 >> 12) & 0xFu);
                        uint4 m4h1 = (uint4)((qh1 >> 16) & 0xFu, (qh1 >> 20) & 0xFu, (qh1 >> 24) & 0xFu, (qh1 >> 28) & 0xFu);
                        int8 bf1_lo = unpack_u8x16_to_f16_b((pk1 & 0x0f0f0f0fu) | ((m4l1 * 0x02040810u) & 0x10101010u));
                        int8 bf1_hi = unpack_u8x16_to_f16_b(((pk1 >> 4) & 0x0f0f0f0fu) | ((m4h1 * 0x02040810u) & 0x10101010u));
                        ushort scm1 = intel_sub_group_block_read_us(dp1 + (size_t)kb * 80 + 16 + sb * 8);
                        float ws1 = d1 * (float)(scm1 & 0xFFu);
                        float wm1 = dm1 * (float)(scm1 >> 8);
                        F32_Q5K_STEP2(bi2, 0, s00, s10);
                        if (nt_tiles > 1) F32_Q5K_STEP2(bi2, 1, s01, s11);
                        if (nt_tiles > 2) F32_Q5K_STEP2(bi2, 2, s02, s12);
                        if (nt_tiles > 3) F32_Q5K_STEP2(bi2, 3, s03, s13);
                        if (nt_tiles > 4) F32_Q5K_STEP2(bi2, 4, s04, s14);
                        if (nt_tiles > 5) F32_Q5K_STEP2(bi2, 5, s05, s15);
                        if (nt_tiles > 6) F32_Q5K_STEP2(bi2, 6, s06, s16);
                        if (nt_tiles > 7) F32_Q5K_STEP2(bi2, 7, s07, s17);
                    } else {
                        F32_Q5K_STEP1(bi2, 0, s00);
                        if (nt_tiles > 1) F32_Q5K_STEP1(bi2, 1, s01);
                        if (nt_tiles > 2) F32_Q5K_STEP1(bi2, 2, s02);
                        if (nt_tiles > 3) F32_Q5K_STEP1(bi2, 3, s03);
                        if (nt_tiles > 4) F32_Q5K_STEP1(bi2, 4, s04);
                        if (nt_tiles > 5) F32_Q5K_STEP1(bi2, 5, s05);
                        if (nt_tiles > 6) F32_Q5K_STEP1(bi2, 6, s06);
                        if (nt_tiles > 7) F32_Q5K_STEP1(bi2, 7, s07);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
#undef F32_Q5K_STEP2
#undef F32_Q5K_STEP1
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

/* Q8_0 x F32 (split-FP16 XMX): local_size = 128, 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q8_f32_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const float * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_ahi_lo[2][512];
    __local uint slm_ahi_hi[2][512];
    __local uint slm_alo_lo[2][512];
    __local uint slm_alo_hi[2][512];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);
    __global const uint *wp1 = wp0 + (size_t)nb * 64;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F32_Q8_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf1_hi, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf1_lo, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define F32_Q8_STEP1(bi_idx, t_idx, a0) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int bk = nb - b0 < 2 ? nb - b0 : 2;
        int bi = lid & 1, ti = lid >> 1;
        int tile = ti >> 3, tm = ti & 7;
        int qoff = (tile << 6) | (tm << 3);
        if (bi < bk && ti < nbt) {
            __global const float *ap = A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32;
            LOAD_F32_SPLIT_SLM(ap, bi, qoff);
        } else if (bi < bk) {
            ZERO_F32_SPLIT_SLM(bi, qoff);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi2 = 0; bi2 < bk; bi2++) {
                    const int b = b0 + bi2;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    uint4 lo1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64);
                    uint4 hi1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    int8 bf1_lo = unpack_s8x16_to_f16_b(lo1);
                    int8 bf1_hi = unpack_s8x16_to_f16_b(hi1);
                    F32_Q8_STEP2(bi2, 0, s00, s10);
                    if (nt_tiles > 1) F32_Q8_STEP2(bi2, 1, s01, s11);
                    if (nt_tiles > 2) F32_Q8_STEP2(bi2, 2, s02, s12);
                    if (nt_tiles > 3) F32_Q8_STEP2(bi2, 3, s03, s13);
                    if (nt_tiles > 4) F32_Q8_STEP2(bi2, 4, s04, s14);
                    if (nt_tiles > 5) F32_Q8_STEP2(bi2, 5, s05, s15);
                    if (nt_tiles > 6) F32_Q8_STEP2(bi2, 6, s06, s16);
                    if (nt_tiles > 7) F32_Q8_STEP2(bi2, 7, s07, s17);
                }
            } else {
                for (int bi2 = 0; bi2 < bk; bi2++) {
                    const int b = b0 + bi2;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    F32_Q8_STEP1(bi2, 0, s00);
                    if (nt_tiles > 1) F32_Q8_STEP1(bi2, 1, s01);
                    if (nt_tiles > 2) F32_Q8_STEP1(bi2, 2, s02);
                    if (nt_tiles > 3) F32_Q8_STEP1(bi2, 3, s03);
                    if (nt_tiles > 4) F32_Q8_STEP1(bi2, 4, s04);
                    if (nt_tiles > 5) F32_Q8_STEP1(bi2, 5, s05);
                    if (nt_tiles > 6) F32_Q8_STEP1(bi2, 6, s06);
                    if (nt_tiles > 7) F32_Q8_STEP1(bi2, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F32_Q8_STEP2
#undef F32_Q8_STEP1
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

/* Fused Q4_0 Gate + Up + Act -> F32 output (split-FP16 XMX): local_size = 128, 128 cols x 64 tokens. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_f32_gate_up_act_slm64(
    __global const uchar *wqs_gate, __global const half *wd_gate,
    __global const uchar *wqs_up,   __global const half *wd_up,
    __global const float * restrict A,
    __global float * restrict dst_f32,
    int ld_dst, int ld_a, int n_tok, int nb, int FF, int act_type)
{
    __local uint slm_ahi_lo[2][512];
    __local uint slm_ahi_hi[2][512];
    __local uint slm_alo_lo[2][512];
    __local uint slm_alo_hi[2][512];

    const int wg_t = (int)get_group_id(0);
    const int wg_r = (int)get_group_id(1);

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = wg_r * 16 + sg_id;
    const int tb    = wg_t * 64;
    const int valid_g0 = (g0 * 8 < FF);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wpg = (__global const uint *)(wqs_gate + (size_t)g0 * nb * 128);
    __global const half *dpg = wd_gate + (size_t)g0 * nb * 8;
    __global const uint *wpu = (__global const uint *)(wqs_up   + (size_t)g0 * nb * 128);
    __global const half *dpu = wd_up   + (size_t)g0 * nb * 8;

    float8 sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f, sg4 = 0.0f, sg5 = 0.0f, sg6 = 0.0f, sg7 = 0.0f;
    float8 su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f, su4 = 0.0f, su5 = 0.0f, su6 = 0.0f, su7 = 0.0f;

#define F32_GU_STEP(bi_idx, t_idx, ag, au) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _dg = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bfg_lo, (float8)0.0f); \
    float8 _du = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bfu_lo, (float8)0.0f); \
    _dg = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bfg_hi, _dg); \
    _du = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bfu_hi, _du); \
    _dg = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bfg_lo, _dg); \
    _du = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bfu_lo, _du); \
    _dg = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bfg_hi, _dg); \
    _du = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bfu_hi, _du); \
    (ag) = fma(_dg, wsg, (ag)); \
    (au) = fma(_du, wsu, (au)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int bk = nb - b0 < 2 ? nb - b0 : 2;
        int bi = lid & 1, ti = lid >> 1;
        int tile = ti >> 3, tm = ti & 7;
        int qoff = (tile << 6) | (tm << 3);
        if (bi < bk && ti < nbt) {
            __global const float *ap = A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32;
            LOAD_F32_SPLIT_SLM(ap, bi, qoff);
        } else if (bi < bk) {
            ZERO_F32_SPLIT_SLM(bi, qoff);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi2 = 0; bi2 < bk; bi2++) {
                const int b = b0 + bi2;
                uint4 pkg = intel_sub_group_block_read4(wpg + (size_t)b * 32);
                uint4 pku = intel_sub_group_block_read4(wpu + (size_t)b * 32);
                float wsg = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpg + (size_t)b * 8)));
                float wsu = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpu + (size_t)b * 8)));
                int8 bfg_lo = unpack_s8x16_to_f16_b((((pkg) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                int8 bfg_hi = unpack_s8x16_to_f16_b(((((pkg) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                int8 bfu_lo = unpack_s8x16_to_f16_b((((pku) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                int8 bfu_hi = unpack_s8x16_to_f16_b(((((pku) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
                F32_GU_STEP(bi2, 0, sg0, su0);
                if (nt_tiles > 1) F32_GU_STEP(bi2, 1, sg1, su1);
                if (nt_tiles > 2) F32_GU_STEP(bi2, 2, sg2, su2);
                if (nt_tiles > 3) F32_GU_STEP(bi2, 3, sg3, su3);
                if (nt_tiles > 4) F32_GU_STEP(bi2, 4, sg4, su4);
                if (nt_tiles > 5) F32_GU_STEP(bi2, 5, sg5, su5);
                if (nt_tiles > 6) F32_GU_STEP(bi2, 6, sg6, su6);
                if (nt_tiles > 7) F32_GU_STEP(bi2, 7, sg7, su7);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F32_GU_STEP

    const int col_global = g0 * 8 + lane;
    if (col_global >= FF) return;

#define WRITE_GU_F32_TILE8(t_base, vg, vu) do { \
    if ((t_base) < nbt) { \
        float8 _act = act_mul8((vg), (vu), act_type); \
        float _a[8] = { _act.s0, _act.s1, _act.s2, _act.s3, _act.s4, _act.s5, _act.s6, _act.s7 }; \
        for (int m = 0; m < 8 && (t_base) + m < nbt; m++) { \
            dst_f32[(size_t)(tb + (t_base) + m) * ld_dst + col_global] = _a[m]; \
        } \
    } \
} while (0)

    WRITE_GU_F32_TILE8( 0, sg0, su0);
    if (nt_tiles > 1) WRITE_GU_F32_TILE8( 8, sg1, su1);
    if (nt_tiles > 2) WRITE_GU_F32_TILE8(16, sg2, su2);
    if (nt_tiles > 3) WRITE_GU_F32_TILE8(24, sg3, su3);
    if (nt_tiles > 4) WRITE_GU_F32_TILE8(32, sg4, su4);
    if (nt_tiles > 5) WRITE_GU_F32_TILE8(40, sg5, su5);
    if (nt_tiles > 6) WRITE_GU_F32_TILE8(48, sg6, su6);
    if (nt_tiles > 7) WRITE_GU_F32_TILE8(56, sg7, su7);
#undef WRITE_GU_F32_TILE8
}

/* =========================================================================
 * IQ4_NL x FP16 XMX GEMM + Inkling-2 / Inkling-2-Loop Kernels
 * ========================================================================= */


/* IQ4_NL x FP16 XMX kernel: local_size = 128 (16 subgroups), 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];
    __local half slm_iq4[16];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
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

#define F16_IQ4_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define F16_IQ4_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    int8 bf1_lo = unpack_iq4nl_lo_to_f16_b(pk1, slm_iq4);
                    int8 bf1_hi = unpack_iq4nl_hi_to_f16_b(pk1, slm_iq4);
                    F16_IQ4_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_IQ4_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) F16_IQ4_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) F16_IQ4_STEP2(bi, 3, s03, s13);
                    if (nt_tiles > 4) F16_IQ4_STEP2(bi, 4, s04, s14);
                    if (nt_tiles > 5) F16_IQ4_STEP2(bi, 5, s05, s15);
                    if (nt_tiles > 6) F16_IQ4_STEP2(bi, 6, s06, s16);
                    if (nt_tiles > 7) F16_IQ4_STEP2(bi, 7, s07, s17);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    F16_IQ4_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_IQ4_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) F16_IQ4_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) F16_IQ4_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) F16_IQ4_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) F16_IQ4_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) F16_IQ4_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) F16_IQ4_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_IQ4_STEP2
#undef F16_IQ4_STEP1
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

/* Low-batch IQ4_NL x FP16 XMX kernel (n_tok <= 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_slm8(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][64];
    __local uint slm_a_hi[4][64];
    __local half slm_iq4[16];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }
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

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    int8 bf1_lo = unpack_iq4nl_lo_to_f16_b(pk1, slm_iq4);
                    int8 bf1_hi = unpack_iq4nl_hi_to_f16_b(pk1, slm_iq4);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1);
                    s0 = fma(_d0, ws0, s0);
                    s1 = fma(_d1, ws1, s1);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    s0 = fma(_d0, ws0, s0);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Mid-batch IQ4_NL x FP16 XMX kernel (n_tok = 9..16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_slm16(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][128];
    __local uint slm_a_hi[4][128];
    __local half slm_iq4[16];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }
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

#define F16_IQ4_16_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define F16_IQ4_16_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    int8 bf1_lo = unpack_iq4nl_lo_to_f16_b(pk1, slm_iq4);
                    int8 bf1_hi = unpack_iq4nl_hi_to_f16_b(pk1, slm_iq4);
                    F16_IQ4_16_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_IQ4_16_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    F16_IQ4_16_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_IQ4_16_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_IQ4_16_STEP2
#undef F16_IQ4_16_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}


/* NVFP4 x FP16 XMX kernel: local_size = 128 (16 subgroups), 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_nvfp4_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];
    __local half slm_fp4[16];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
        slm_fp4[lid] = (half)kv[lid];
    }
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb * 8;
    __global const ushort *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define F16_NVFP4_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f); \
    float8 _d1_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (float8)0.0f); \
    (a0) = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, (a0))); \
    (a1) = fma(_d1_lo, ws1_lo, fma(_d1_hi, ws1_hi, (a1))); \
} while (0)

#define F16_NVFP4_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f); \
    (a0) = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    uint ds1 = (uint)intel_sub_group_block_read_us(dp1 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    float ws1_lo = gpu_ue4m3_to_f32(ds1 & 0xFFu);
                    float ws1_hi = gpu_ue4m3_to_f32(ds1 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    int8 bf1_lo = unpack_nvfp4_sub_to_f16_b(pk1.s01, slm_fp4);
                    int8 bf1_hi = unpack_nvfp4_sub_to_f16_b(pk1.s23, slm_fp4);
                    F16_NVFP4_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_NVFP4_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) F16_NVFP4_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) F16_NVFP4_STEP2(bi, 3, s03, s13);
                    if (nt_tiles > 4) F16_NVFP4_STEP2(bi, 4, s04, s14);
                    if (nt_tiles > 5) F16_NVFP4_STEP2(bi, 5, s05, s15);
                    if (nt_tiles > 6) F16_NVFP4_STEP2(bi, 6, s06, s16);
                    if (nt_tiles > 7) F16_NVFP4_STEP2(bi, 7, s07, s17);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    F16_NVFP4_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_NVFP4_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) F16_NVFP4_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) F16_NVFP4_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) F16_NVFP4_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) F16_NVFP4_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) F16_NVFP4_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) F16_NVFP4_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_NVFP4_STEP2
#undef F16_NVFP4_STEP1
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

/* Low-batch NVFP4 x FP16 XMX kernel (n_tok <= 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_nvfp4_f16_xmx_slm8(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][64];
    __local uint slm_a_hi[4][64];
    __local half slm_fp4[16];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
        slm_fp4[lid] = (half)kv[lid];
    }
    const int g0    = (local_wg * 4 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 8;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb * 8;
    __global const ushort *dp1 = dp0 + (size_t)nb * 8;

    float8 s0 = 0.0f, s1 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    uint ds1 = (uint)intel_sub_group_block_read_us(dp1 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    float ws1_lo = gpu_ue4m3_to_f32(ds1 & 0xFFu);
                    float ws1_hi = gpu_ue4m3_to_f32(ds1 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    int8 bf1_lo = unpack_nvfp4_sub_to_f16_b(pk1.s01, slm_fp4);
                    int8 bf1_hi = unpack_nvfp4_sub_to_f16_b(pk1.s23, slm_fp4);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d1_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f);
                    float8 _d1_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (float8)0.0f);
                    s0 = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, s0));
                    s1 = fma(_d1_lo, ws1_lo, fma(_d1_hi, ws1_hi, s1));
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f);
                    s0 = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, s0));
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Mid-batch NVFP4 x FP16 XMX kernel (n_tok = 9..16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_nvfp4_f16_xmx_slm16(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][128];
    __local uint slm_a_hi[4][128];
    __local half slm_fp4[16];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
        slm_fp4[lid] = (half)kv[lid];
    }
    const int g0    = (local_wg * 8 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 16;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 16 ? n_tok - tb : 16;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb * 8;
    __global const ushort *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

#define F16_NVFP4_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f); \
    float8 _d1_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (float8)0.0f); \
    (a0) = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, (a0))); \
    (a1) = fma(_d1_lo, ws1_lo, fma(_d1_hi, ws1_hi, (a1))); \
} while (0)

#define F16_NVFP4_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f); \
    (a0) = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    uint ds1 = (uint)intel_sub_group_block_read_us(dp1 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    float ws1_lo = gpu_ue4m3_to_f32(ds1 & 0xFFu);
                    float ws1_hi = gpu_ue4m3_to_f32(ds1 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    int8 bf1_lo = unpack_nvfp4_sub_to_f16_b(pk1.s01, slm_fp4);
                    int8 bf1_hi = unpack_nvfp4_sub_to_f16_b(pk1.s23, slm_fp4);
                    F16_NVFP4_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) F16_NVFP4_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    F16_NVFP4_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) F16_NVFP4_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef F16_NVFP4_STEP2
#undef F16_NVFP4_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}


__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_nvfp4_f16_xmx_grouped_slm8(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint slm_a_lo[4][64];
    __local uint slm_a_hi[4][64];
    __local half slm_fp4[16];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
        slm_fp4[lid] = (half)kv[lid];
    }

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 8 ? td.s2 - td.s3 : 8;
    const int g0     = ((int)get_group_id(0) * 4 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb * 8;
    __global const ushort *dp1 = dp0 + (size_t)nb * 8;

    float8 s0 = 0.0f, s1 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    uint ds1 = (uint)intel_sub_group_block_read_us(dp1 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    float ws1_lo = gpu_ue4m3_to_f32(ds1 & 0xFFu);
                    float ws1_hi = gpu_ue4m3_to_f32(ds1 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    int8 bf1_lo = unpack_nvfp4_sub_to_f16_b(pk1.s01, slm_fp4);
                    int8 bf1_hi = unpack_nvfp4_sub_to_f16_b(pk1.s23, slm_fp4);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d1_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f);
                    float8 _d1_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (float8)0.0f);
                    s0 = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, s0));
                    s1 = fma(_d1_lo, ws1_lo, fma(_d1_hi, ws1_hi, s1));
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f);
                    s0 = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, s0));
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Indirect grouped NVFP4 x FP16 XMX kernel (tile_m = 16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_nvfp4_f16_xmx_grouped_slm16(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint slm_a_lo[4][128];
    __local uint slm_a_hi[4][128];
    __local half slm_fp4[16];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
        slm_fp4[lid] = (half)kv[lid];
    }

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 16 ? td.s2 - td.s3 : 16;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0     = ((int)get_group_id(0) * 8 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb * 8;
    __global const ushort *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

#define GRP_NVFP4_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f); \
    float8 _d1_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (float8)0.0f); \
    (a0) = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, (a0))); \
    (a1) = fma(_d1_lo, ws1_lo, fma(_d1_hi, ws1_hi, (a1))); \
} while (0)

#define GRP_NVFP4_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0_lo = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d0_hi = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f); \
    (a0) = fma(_d0_lo, ws0_lo, fma(_d0_hi, ws0_hi, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    uint ds1 = (uint)intel_sub_group_block_read_us(dp1 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    float ws1_lo = gpu_ue4m3_to_f32(ds1 & 0xFFu);
                    float ws1_hi = gpu_ue4m3_to_f32(ds1 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    int8 bf1_lo = unpack_nvfp4_sub_to_f16_b(pk1.s01, slm_fp4);
                    int8 bf1_hi = unpack_nvfp4_sub_to_f16_b(pk1.s23, slm_fp4);
                    GRP_NVFP4_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) GRP_NVFP4_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint ds0 = (uint)intel_sub_group_block_read_us(dp0 + (size_t)b * 8);
                    float ws0_lo = gpu_ue4m3_to_f32(ds0 & 0xFFu);
                    float ws0_hi = gpu_ue4m3_to_f32(ds0 >> 8);
                    int8 bf0_lo = unpack_nvfp4_sub_to_f16_b(pk0.s01, slm_fp4);
                    int8 bf0_hi = unpack_nvfp4_sub_to_f16_b(pk0.s23, slm_fp4);
                    GRP_NVFP4_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) GRP_NVFP4_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef GRP_NVFP4_STEP2
#undef GRP_NVFP4_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}

/* Indirect grouped Q8_0 x FP16 XMX kernel (tile_m = 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q8_f16_xmx_grouped_slm8(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint slm_a_lo[4][64];
    __local uint slm_a_hi[4][64];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 8 ? td.s2 - td.s3 : 8;
    const int g0     = ((int)get_group_id(0) * 4 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);
    __global const uint *wp1 = wp0 + (size_t)nb * 64;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0 = 0.0f, s1 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    uint4 lo1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64);
                    uint4 hi1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    int8 bf1_lo = unpack_s8x16_to_f16_b(lo1);
                    int8 bf1_hi = unpack_s8x16_to_f16_b(hi1);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1);
                    s0 = fma(_d0, ws0, s0);
                    s1 = fma(_d1, ws1, s1);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    s0 = fma(_d0, ws0, s0);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Indirect grouped Q8_0 x FP16 XMX kernel (tile_m = 16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q8_f16_xmx_grouped_slm16(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint slm_a_lo[4][128];
    __local uint slm_a_hi[4][128];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 16 ? td.s2 - td.s3 : 16;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0     = ((int)get_group_id(0) * 8 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);
    __global const uint *wp1 = wp0 + (size_t)nb * 64;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

#define GRP_Q8_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define GRP_Q8_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    uint4 lo1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64);
                    uint4 hi1 = intel_sub_group_block_read4(wp1 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    int8 bf1_lo = unpack_s8x16_to_f16_b(lo1);
                    int8 bf1_hi = unpack_s8x16_to_f16_b(hi1);
                    GRP_Q8_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) GRP_Q8_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 lo0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64);
                    uint4 hi0 = intel_sub_group_block_read4(wp0 + (size_t)b * 64 + 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_s8x16_to_f16_b(lo0);
                    int8 bf0_hi = unpack_s8x16_to_f16_b(hi0);
                    GRP_Q8_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) GRP_Q8_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef GRP_Q8_STEP2
#undef GRP_Q8_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}

/* Indirect grouped IQ4_NL / IQ4_XS x FP16 XMX kernel (tile_m = 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_grouped_slm8(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint slm_a_lo[4][64];
    __local uint slm_a_hi[4][64];
    __local half slm_iq4[16];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 8 ? td.s2 - td.s3 : 8;
    const int g0     = ((int)get_group_id(0) * 4 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s0 = 0.0f, s1 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    int8 bf1_lo = unpack_iq4nl_lo_to_f16_b(pk1, slm_iq4);
                    int8 bf1_hi = unpack_iq4nl_hi_to_f16_b(pk1, slm_iq4);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1);
                    s0 = fma(_d0, ws0, s0);
                    s1 = fma(_d1, ws1, s1);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    s0 = fma(_d0, ws0, s0);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Indirect grouped IQ4_NL / IQ4_XS x FP16 XMX kernel (tile_m = 16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_grouped_slm16(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint slm_a_lo[4][128];
    __local uint slm_a_hi[4][128];
    __local half slm_iq4[16];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 16 ? td.s2 - td.s3 : 16;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0     = ((int)get_group_id(0) * 8 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

#define GRP_IQ4_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define GRP_IQ4_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    int8 bf1_lo = unpack_iq4nl_lo_to_f16_b(pk1, slm_iq4);
                    int8 bf1_hi = unpack_iq4nl_hi_to_f16_b(pk1, slm_iq4);
                    GRP_IQ4_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) GRP_IQ4_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    GRP_IQ4_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) GRP_IQ4_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef GRP_IQ4_STEP2
#undef GRP_IQ4_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}

/* Indirect grouped IQ4_NL / IQ4_XS x FP16 XMX kernel (tile_m = 32): local_size = 64 (8 subgroups), 128 rows x 32 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_grouped_slm32(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint slm_a_lo[4][256];
    __local uint slm_a_hi[4][256];
    __local half slm_iq4[16];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 32 ? td.s2 - td.s3 : 32;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0     = ((int)get_group_id(0) * 8 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 8;
    __global const half *dp1 = dp0 + (size_t)nb * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

#define GRP_IQ4_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define GRP_IQ4_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int pass = 0; pass < 2; pass++) {
            int idx = pass * 64 + lid;
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    int8 bf1_lo = unpack_iq4nl_lo_to_f16_b(pk1, slm_iq4);
                    int8 bf1_hi = unpack_iq4nl_hi_to_f16_b(pk1, slm_iq4);
                    GRP_IQ4_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) GRP_IQ4_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) GRP_IQ4_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) GRP_IQ4_STEP2(bi, 3, s03, s13);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 8)));
                    int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                    int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                    GRP_IQ4_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) GRP_IQ4_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) GRP_IQ4_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) GRP_IQ4_STEP1(bi, 3, s03);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef GRP_IQ4_STEP2
#undef GRP_IQ4_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8,  s01, s11);
    if (nt_tiles > 2) WRITE_TILE8(16, s02, s12);
    if (nt_tiles > 3) WRITE_TILE8(24, s03, s13);
}

#define WRITE_GU_SILU_TILE8(t_base, vg0, vg1, vu0, vu1) do { \
    float ag0[8] = { (vg0).s0, (vg0).s1, (vg0).s2, (vg0).s3, (vg0).s4, (vg0).s5, (vg0).s6, (vg0).s7 }; \
    float ag1[8] = { (vg1).s0, (vg1).s1, (vg1).s2, (vg1).s3, (vg1).s4, (vg1).s5, (vg1).s6, (vg1).s7 }; \
    float au0[8] = { (vu0).s0, (vu0).s1, (vu0).s2, (vu0).s3, (vu0).s4, (vu0).s5, (vu0).s6, (vu0).s7 }; \
    float au1[8] = { (vu1).s0, (vu1).s1, (vu1).s2, (vu1).s3, (vu1).s4, (vu1).s5, (vu1).s6, (vu1).s7 }; \
    for (int m = 0; m < 8 && (t_base) + m < nbt; m++) { \
        __global half *yp = h_out + (size_t)(tb + (t_base) + m) * ldy; \
        if (row0 < out_rows) yp[row0] = (half)((ag0[m] / (1.0f + native_exp(-ag0[m]))) * au0[m]); \
        if (valid_g1 && row1 < out_rows) yp[row1] = (half)((ag1[m] / (1.0f + native_exp(-ag1[m]))) * au1[m]); \
    } \
} while (0)

/* Fused grouped gate+up+SiLU->f16 IQ4_NL/IQ4_XS XMX kernels (tile_m = 8, 16, 32). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm8(
    __global const uchar *g_wqs_base, __global const half *g_wd_base,
    __global const uchar *u_wqs_base, __global const half *u_wd_base,
    __global half *h_out,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;
    __local uint slm_a_lo[4][64];
    __local uint slm_a_hi[4][64];
    __local half slm_iq4[16];
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id(), lid = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }
    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0, tb = td.s1 + td.s3;
    const int nbt = td.s2 - td.s3 < 8 ? td.s2 - td.s3 : 8;
    const int g0 = ((int)get_group_id(0) * 4 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows), valid_g1 = (g0 * 8 + 8 < out_rows);
    __global const uint *g_wp0 = (__global const uint *)(g_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *g_wp1 = g_wp0 + (size_t)nb * 32;
    __global const half *g_dp0 = g_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *g_dp1 = g_dp0 + (size_t)nb * 8;
    __global const uint *u_wp0 = (__global const uint *)(u_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *u_wp1 = u_wp0 + (size_t)nb * 32;
    __global const half *u_dp0 = u_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *u_dp1 = u_dp0 + (size_t)nb * 8;
    float8 sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2, qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap), 0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                uint4 pk0 = intel_sub_group_block_read4(g_wp0 + (size_t)b * 32);
                float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp0 + (size_t)b * 8)));
                int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                float8 _dg0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                _dg0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _dg0);
                sg0 = fma(_dg0, ws0, sg0);
                uint4 upk0 = intel_sub_group_block_read4(u_wp0 + (size_t)b * 32);
                float uws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp0 + (size_t)b * 8)));
                int8 ubf0_lo = unpack_iq4nl_lo_to_f16_b(upk0, slm_iq4);
                int8 ubf0_hi = unpack_iq4nl_hi_to_f16_b(upk0, slm_iq4);
                float8 _du0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, ubf0_lo, (float8)0.0f);
                _du0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, ubf0_hi, _du0);
                su0 = fma(_du0, uws0, su0);
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(g_wp1 + (size_t)b * 32);
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp1 + (size_t)b * 8)));
                    int8 bf1_lo = unpack_iq4nl_lo_to_f16_b(pk1, slm_iq4);
                    int8 bf1_hi = unpack_iq4nl_hi_to_f16_b(pk1, slm_iq4);
                    float8 _dg1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    _dg1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _dg1);
                    sg1 = fma(_dg1, ws1, sg1);
                    uint4 upk1 = intel_sub_group_block_read4(u_wp1 + (size_t)b * 32);
                    float uws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp1 + (size_t)b * 8)));
                    int8 ubf1_lo = unpack_iq4nl_lo_to_f16_b(upk1, slm_iq4);
                    int8 ubf1_hi = unpack_iq4nl_hi_to_f16_b(upk1, slm_iq4);
                    float8 _du1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, ubf1_lo, (float8)0.0f);
                    _du1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, ubf1_hi, _du1);
                    su1 = fma(_du1, uws1, su1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_GU_SILU_TILE8(0, sg0, sg1, su0, su1);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm16(
    __global const uchar *g_wqs_base, __global const half *g_wd_base,
    __global const uchar *u_wqs_base, __global const half *u_wd_base,
    __global half *h_out,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;
    __local uint slm_a_lo[4][128];
    __local uint slm_a_hi[4][128];
    __local half slm_iq4[16];
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id(), lid = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }
    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0, tb = td.s1 + td.s3;
    const int nbt = td.s2 - td.s3 < 16 ? td.s2 - td.s3 : 16;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0 = ((int)get_group_id(0) * 8 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows), valid_g1 = (g0 * 8 + 8 < out_rows);
    __global const uint *g_wp0 = (__global const uint *)(g_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *g_wp1 = g_wp0 + (size_t)nb * 32;
    __global const half *g_dp0 = g_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *g_dp1 = g_dp0 + (size_t)nb * 8;
    __global const uint *u_wp0 = (__global const uint *)(u_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *u_wp1 = u_wp0 + (size_t)nb * 32;
    __global const half *u_dp0 = u_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *u_dp1 = u_dp0 + (size_t)nb * 8;
    float8 sg00 = 0.0f, sg01 = 0.0f, sg10 = 0.0f, sg11 = 0.0f;
    float8 su00 = 0.0f, su01 = 0.0f, su10 = 0.0f, su11 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2, tile = ti >> 3, tm = ti & 7, qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap), 0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 g_pk0 = intel_sub_group_block_read4(g_wp0 + (size_t)b * 32);
                float g_ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp0 + (size_t)b * 8)));
                int8 g_bf0_lo = unpack_iq4nl_lo_to_f16_b(g_pk0, slm_iq4);
                int8 g_bf0_hi = unpack_iq4nl_hi_to_f16_b(g_pk0, slm_iq4);
                uint4 u_pk0 = intel_sub_group_block_read4(u_wp0 + (size_t)b * 32);
                float u_ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp0 + (size_t)b * 8)));
                int8 u_bf0_lo = unpack_iq4nl_lo_to_f16_b(u_pk0, slm_iq4);
                int8 u_bf0_hi = unpack_iq4nl_hi_to_f16_b(u_pk0, slm_iq4);
                int8 _alo0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                int8 _ahi0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                sg00 = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi0, g_bf0_hi, intel_sub_group_f16_f16_matrix_mad_k16(_alo0, g_bf0_lo, (float8)0.0f)), g_ws0, sg00);
                su00 = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi0, u_bf0_hi, intel_sub_group_f16_f16_matrix_mad_k16(_alo0, u_bf0_lo, (float8)0.0f)), u_ws0, su00);
                if (nt_tiles > 1) {
                    int8 _alo1 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][64]));
                    int8 _ahi1 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][64]));
                    sg01 = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi1, g_bf0_hi, intel_sub_group_f16_f16_matrix_mad_k16(_alo1, g_bf0_lo, (float8)0.0f)), g_ws0, sg01);
                    su01 = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi1, u_bf0_hi, intel_sub_group_f16_f16_matrix_mad_k16(_alo1, u_bf0_lo, (float8)0.0f)), u_ws0, su01);
                }
                if (valid_g1) {
                    uint4 g_pk1 = intel_sub_group_block_read4(g_wp1 + (size_t)b * 32);
                    float g_ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp1 + (size_t)b * 8)));
                    int8 g_bf1_lo = unpack_iq4nl_lo_to_f16_b(g_pk1, slm_iq4);
                    int8 g_bf1_hi = unpack_iq4nl_hi_to_f16_b(g_pk1, slm_iq4);
                    uint4 u_pk1 = intel_sub_group_block_read4(u_wp1 + (size_t)b * 32);
                    float u_ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp1 + (size_t)b * 8)));
                    int8 u_bf1_lo = unpack_iq4nl_lo_to_f16_b(u_pk1, slm_iq4);
                    int8 u_bf1_hi = unpack_iq4nl_hi_to_f16_b(u_pk1, slm_iq4);
                    sg10 = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi0, g_bf1_hi, intel_sub_group_f16_f16_matrix_mad_k16(_alo0, g_bf1_lo, (float8)0.0f)), g_ws1, sg10);
                    su10 = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi0, u_bf1_hi, intel_sub_group_f16_f16_matrix_mad_k16(_alo0, u_bf1_lo, (float8)0.0f)), u_ws1, su10);
                    if (nt_tiles > 1) {
                        int8 _alo1 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][64]));
                        int8 _ahi1 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][64]));
                        sg11 = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi1, g_bf1_hi, intel_sub_group_f16_f16_matrix_mad_k16(_alo1, g_bf1_lo, (float8)0.0f)), g_ws1, sg11);
                        su11 = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi1, u_bf1_hi, intel_sub_group_f16_f16_matrix_mad_k16(_alo1, u_bf1_lo, (float8)0.0f)), u_ws1, su11);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_GU_SILU_TILE8(0, sg00, sg10, su00, su10);
    if (nt_tiles > 1) WRITE_GU_SILU_TILE8(8, sg01, sg11, su01, su11);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm32(
    __global const uchar *g_wqs_base, __global const half *g_wd_base,
    __global const uchar *u_wqs_base, __global const half *u_wd_base,
    __global half *h_out,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;
    __local uint slm_a_lo[4][256];
    __local uint slm_a_hi[4][256];
    __local half slm_iq4[16];
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id(), lid = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }
    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0, tb = td.s1 + td.s3;
    const int nbt = td.s2 - td.s3 < 32 ? td.s2 - td.s3 : 32;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0 = ((int)get_group_id(0) * 8 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows), valid_g1 = (g0 * 8 + 8 < out_rows);
    __global const uint *g_wp0 = (__global const uint *)(g_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *g_wp1 = g_wp0 + (size_t)nb * 32;
    __global const half *g_dp0 = g_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *g_dp1 = g_dp0 + (size_t)nb * 8;
    __global const uint *u_wp0 = (__global const uint *)(u_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *u_wp1 = u_wp0 + (size_t)nb * 32;
    __global const half *u_dp0 = u_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *u_dp1 = u_dp0 + (size_t)nb * 8;
    float8 sg00 = 0.0f, sg01 = 0.0f, sg02 = 0.0f, sg03 = 0.0f;
    float8 sg10 = 0.0f, sg11 = 0.0f, sg12 = 0.0f, sg13 = 0.0f;
    float8 su00 = 0.0f, su01 = 0.0f, su02 = 0.0f, su03 = 0.0f;
    float8 su10 = 0.0f, su11 = 0.0f, su12 = 0.0f, su13 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int pass = 0; pass < 2; pass++) {
            int idx = pass * 64 + lid;
            int bi = idx & 3, ti = idx >> 2, tile = ti >> 3, tm = ti & 7, qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap), 0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                uint4 g_pk0 = intel_sub_group_block_read4(g_wp0 + (size_t)b * 32);
                float g_ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp0 + (size_t)b * 8)));
                int8 g_bf0_lo = unpack_iq4nl_lo_to_f16_b(g_pk0, slm_iq4);
                int8 g_bf0_hi = unpack_iq4nl_hi_to_f16_b(g_pk0, slm_iq4);
                uint4 u_pk0 = intel_sub_group_block_read4(u_wp0 + (size_t)b * 32);
                float u_ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp0 + (size_t)b * 8)));
                int8 u_bf0_lo = unpack_iq4nl_lo_to_f16_b(u_pk0, slm_iq4);
                int8 u_bf0_hi = unpack_iq4nl_hi_to_f16_b(u_pk0, slm_iq4);
                #define GU32_STEP(t_idx, s_g, s_u, b_lo, b_hi, w_s, u_lo, u_hi, u_ws) do { \
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][(t_idx) << 6])); \
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][(t_idx) << 6])); \
                    (s_g) = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi, (b_hi), intel_sub_group_f16_f16_matrix_mad_k16(_alo, (b_lo), (float8)0.0f)), (w_s), (s_g)); \
                    (s_u) = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi, (u_hi), intel_sub_group_f16_f16_matrix_mad_k16(_alo, (u_lo), (float8)0.0f)), (u_ws), (s_u)); \
                } while (0)
                GU32_STEP(0, sg00, su00, g_bf0_lo, g_bf0_hi, g_ws0, u_bf0_lo, u_bf0_hi, u_ws0);
                if (nt_tiles > 1) GU32_STEP(1, sg01, su01, g_bf0_lo, g_bf0_hi, g_ws0, u_bf0_lo, u_bf0_hi, u_ws0);
                if (nt_tiles > 2) GU32_STEP(2, sg02, su02, g_bf0_lo, g_bf0_hi, g_ws0, u_bf0_lo, u_bf0_hi, u_ws0);
                if (nt_tiles > 3) GU32_STEP(3, sg03, su03, g_bf0_lo, g_bf0_hi, g_ws0, u_bf0_lo, u_bf0_hi, u_ws0);
                if (valid_g1) {
                    uint4 g_pk1 = intel_sub_group_block_read4(g_wp1 + (size_t)b * 32);
                    float g_ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp1 + (size_t)b * 8)));
                    int8 g_bf1_lo = unpack_iq4nl_lo_to_f16_b(g_pk1, slm_iq4);
                    int8 g_bf1_hi = unpack_iq4nl_hi_to_f16_b(g_pk1, slm_iq4);
                    uint4 u_pk1 = intel_sub_group_block_read4(u_wp1 + (size_t)b * 32);
                    float u_ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp1 + (size_t)b * 8)));
                    int8 u_bf1_lo = unpack_iq4nl_lo_to_f16_b(u_pk1, slm_iq4);
                    int8 u_bf1_hi = unpack_iq4nl_hi_to_f16_b(u_pk1, slm_iq4);
                    GU32_STEP(0, sg10, su10, g_bf1_lo, g_bf1_hi, g_ws1, u_bf1_lo, u_bf1_hi, u_ws1);
                    if (nt_tiles > 1) GU32_STEP(1, sg11, su11, g_bf1_lo, g_bf1_hi, g_ws1, u_bf1_lo, u_bf1_hi, u_ws1);
                    if (nt_tiles > 2) GU32_STEP(2, sg12, su12, g_bf1_lo, g_bf1_hi, g_ws1, u_bf1_lo, u_bf1_hi, u_ws1);
                    if (nt_tiles > 3) GU32_STEP(3, sg13, su13, g_bf1_lo, g_bf1_hi, g_ws1, u_bf1_lo, u_bf1_hi, u_ws1);
                }
                #undef GU32_STEP
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_GU_SILU_TILE8(0,  sg00, sg10, su00, su10);
    if (nt_tiles > 1) WRITE_GU_SILU_TILE8(8,  sg01, sg11, su01, su11);
    if (nt_tiles > 2) WRITE_GU_SILU_TILE8(16, sg02, sg12, su02, su12);
    if (nt_tiles > 3) WRITE_GU_SILU_TILE8(24, sg03, sg13, su03, su13);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm64(
    __global const uchar *g_wqs_base, __global const half *g_wd_base,
    __global const uchar *u_wqs_base, __global const half *u_wd_base,
    __global half *h_out,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];
    __local half slm_iq4[16];
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id(), lid = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }
    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0, tb = td.s1 + td.s3;
    const int nbt = td.s2 - td.s3 < 64 ? td.s2 - td.s3 : 64;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0 = ((int)get_group_id(0) * 16 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows), valid_g1 = (g0 * 8 + 8 < out_rows);
    __global const uint *g_wp0 = (__global const uint *)(g_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *g_wp1 = g_wp0 + (size_t)nb * 32;
    __global const half *g_dp0 = g_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *g_dp1 = g_dp0 + (size_t)nb * 8;
    __global const uint *u_wp0 = (__global const uint *)(u_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *u_wp1 = u_wp0 + (size_t)nb * 32;
    __global const half *u_dp0 = u_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *u_dp1 = u_dp0 + (size_t)nb * 8;
    float8 sg00 = 0.0f, sg01 = 0.0f, sg02 = 0.0f, sg03 = 0.0f, sg04 = 0.0f, sg05 = 0.0f, sg06 = 0.0f, sg07 = 0.0f;
    float8 sg10 = 0.0f, sg11 = 0.0f, sg12 = 0.0f, sg13 = 0.0f, sg14 = 0.0f, sg15 = 0.0f, sg16 = 0.0f, sg17 = 0.0f;
    float8 su00 = 0.0f, su01 = 0.0f, su02 = 0.0f, su03 = 0.0f, su04 = 0.0f, su05 = 0.0f, su06 = 0.0f, su07 = 0.0f;
    float8 su10 = 0.0f, su11 = 0.0f, su12 = 0.0f, su13 = 0.0f, su14 = 0.0f, su15 = 0.0f, su16 = 0.0f, su17 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2, tile = ti >> 3, tm = ti & 7, qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap), 0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            #define GU64_STEP(t_idx, s_acc, b_lo, b_hi, w_s) do { \
                int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][(t_idx) << 6])); \
                int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][(t_idx) << 6])); \
                (s_acc) = fma(intel_sub_group_f16_f16_matrix_mad_k16(_ahi, (b_hi), intel_sub_group_f16_f16_matrix_mad_k16(_alo, (b_lo), (float8)0.0f)), (w_s), (s_acc)); \
            } while (0)
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                {
                    uint4 pk = intel_sub_group_block_read4(g_wp0 + (size_t)b * 32);
                    float ws = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp0 + (size_t)b * 8)));
                    int8 bf_lo = unpack_iq4nl_lo_to_f16_b(pk, slm_iq4);
                    int8 bf_hi = unpack_iq4nl_hi_to_f16_b(pk, slm_iq4);
                    GU64_STEP(0, sg00, bf_lo, bf_hi, ws);
                    if (nt_tiles > 1) GU64_STEP(1, sg01, bf_lo, bf_hi, ws);
                    if (nt_tiles > 2) GU64_STEP(2, sg02, bf_lo, bf_hi, ws);
                    if (nt_tiles > 3) GU64_STEP(3, sg03, bf_lo, bf_hi, ws);
                    if (nt_tiles > 4) GU64_STEP(4, sg04, bf_lo, bf_hi, ws);
                    if (nt_tiles > 5) GU64_STEP(5, sg05, bf_lo, bf_hi, ws);
                    if (nt_tiles > 6) GU64_STEP(6, sg06, bf_lo, bf_hi, ws);
                    if (nt_tiles > 7) GU64_STEP(7, sg07, bf_lo, bf_hi, ws);
                }
                {
                    uint4 pk = intel_sub_group_block_read4(u_wp0 + (size_t)b * 32);
                    float ws = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp0 + (size_t)b * 8)));
                    int8 bf_lo = unpack_iq4nl_lo_to_f16_b(pk, slm_iq4);
                    int8 bf_hi = unpack_iq4nl_hi_to_f16_b(pk, slm_iq4);
                    GU64_STEP(0, su00, bf_lo, bf_hi, ws);
                    if (nt_tiles > 1) GU64_STEP(1, su01, bf_lo, bf_hi, ws);
                    if (nt_tiles > 2) GU64_STEP(2, su02, bf_lo, bf_hi, ws);
                    if (nt_tiles > 3) GU64_STEP(3, su03, bf_lo, bf_hi, ws);
                    if (nt_tiles > 4) GU64_STEP(4, su04, bf_lo, bf_hi, ws);
                    if (nt_tiles > 5) GU64_STEP(5, su05, bf_lo, bf_hi, ws);
                    if (nt_tiles > 6) GU64_STEP(6, su06, bf_lo, bf_hi, ws);
                    if (nt_tiles > 7) GU64_STEP(7, su07, bf_lo, bf_hi, ws);
                }
                if (valid_g1) {
                    {
                        uint4 pk = intel_sub_group_block_read4(g_wp1 + (size_t)b * 32);
                        float ws = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp1 + (size_t)b * 8)));
                        int8 bf_lo = unpack_iq4nl_lo_to_f16_b(pk, slm_iq4);
                        int8 bf_hi = unpack_iq4nl_hi_to_f16_b(pk, slm_iq4);
                        GU64_STEP(0, sg10, bf_lo, bf_hi, ws);
                        if (nt_tiles > 1) GU64_STEP(1, sg11, bf_lo, bf_hi, ws);
                        if (nt_tiles > 2) GU64_STEP(2, sg12, bf_lo, bf_hi, ws);
                        if (nt_tiles > 3) GU64_STEP(3, sg13, bf_lo, bf_hi, ws);
                        if (nt_tiles > 4) GU64_STEP(4, sg14, bf_lo, bf_hi, ws);
                        if (nt_tiles > 5) GU64_STEP(5, sg15, bf_lo, bf_hi, ws);
                        if (nt_tiles > 6) GU64_STEP(6, sg16, bf_lo, bf_hi, ws);
                        if (nt_tiles > 7) GU64_STEP(7, sg17, bf_lo, bf_hi, ws);
                    }
                    {
                        uint4 pk = intel_sub_group_block_read4(u_wp1 + (size_t)b * 32);
                        float ws = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp1 + (size_t)b * 8)));
                        int8 bf_lo = unpack_iq4nl_lo_to_f16_b(pk, slm_iq4);
                        int8 bf_hi = unpack_iq4nl_hi_to_f16_b(pk, slm_iq4);
                        GU64_STEP(0, su10, bf_lo, bf_hi, ws);
                        if (nt_tiles > 1) GU64_STEP(1, su11, bf_lo, bf_hi, ws);
                        if (nt_tiles > 2) GU64_STEP(2, su12, bf_lo, bf_hi, ws);
                        if (nt_tiles > 3) GU64_STEP(3, su13, bf_lo, bf_hi, ws);
                        if (nt_tiles > 4) GU64_STEP(4, su14, bf_lo, bf_hi, ws);
                        if (nt_tiles > 5) GU64_STEP(5, su15, bf_lo, bf_hi, ws);
                        if (nt_tiles > 6) GU64_STEP(6, su16, bf_lo, bf_hi, ws);
                        if (nt_tiles > 7) GU64_STEP(7, su17, bf_lo, bf_hi, ws);
                    }
                }
            }
            #undef GU64_STEP
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_GU_SILU_TILE8(0,  sg00, sg10, su00, su10);
    if (nt_tiles > 1) WRITE_GU_SILU_TILE8(8,  sg01, sg11, su01, su11);
    if (nt_tiles > 2) WRITE_GU_SILU_TILE8(16, sg02, sg12, su02, su12);
    if (nt_tiles > 3) WRITE_GU_SILU_TILE8(24, sg03, sg13, su03, su13);
    if (nt_tiles > 4) WRITE_GU_SILU_TILE8(32, sg04, sg14, su04, su14);
    if (nt_tiles > 5) WRITE_GU_SILU_TILE8(40, sg05, sg15, su05, su15);
    if (nt_tiles > 6) WRITE_GU_SILU_TILE8(48, sg06, sg16, su06, su16);
    if (nt_tiles > 7) WRITE_GU_SILU_TILE8(56, sg07, sg17, su07, su17);
}

/* Indirect grouped Q4_1 / Q4_K x FP16 XMX kernel (tile_m = 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_f16_xmx_grouped_slm8(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint  slm_a_lo[4][64];
    __local uint  slm_a_hi[4][64];
    __local float slm_asum[4][8];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 8 ? td.s2 - td.s3 : 8;
    const int g0     = ((int)get_group_id(0) * 4 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 16;
    __global const half *dp1 = dp0 + (size_t)nb * 16;

    float8 s0 = 0.0f, s1 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, tm = lid >> 2;
            int qoff = tm << 3;
            if (bi < bk && tm < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + tm) * ld_a + (size_t)(b0 + bi) * 32);
                uint8 lo_u = vload8(0, ap);
                uint8 hi_u = vload8(0, ap + 8);
                vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][tm] = sum_f16x32_pair(lo_u, hi_u);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][tm] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 bf1_lo = unpack_u8x16_to_f16_b(pk1 & 0x0f0f0f0fu);
                    int8 bf1_hi = unpack_u8x16_to_f16_b((pk1 >> 4) & 0x0f0f0f0fu);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _as = vload8(0, &slm_asum[bi][0]);
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1);
                    s0 = fma(_d0, ws0, fma(_as, wm0, s0));
                    s1 = fma(_d1, ws1, fma(_as, wm1, s1));
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][0]));
                    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][0]));
                    float8 _as = vload8(0, &slm_asum[bi][0]);
                    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);
                    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);
                    s0 = fma(_d0, ws0, fma(_as, wm0, s0));
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s0, s1);
}

/* Indirect grouped Q4_1 / Q4_K x FP16 XMX kernel (tile_m = 16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_f16_xmx_grouped_slm16(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint  slm_a_lo[4][128];
    __local uint  slm_a_hi[4][128];
    __local float slm_asum[4][16];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 16 ? td.s2 - td.s3 : 16;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0     = ((int)get_group_id(0) * 8 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 16;
    __global const half *dp1 = dp0 + (size_t)nb * 16;

    float8 s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;

#define GRP_Q41_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
    (a1) = fma(_d1, ws1, fma(_as, wm1, (a1))); \
} while (0)

#define GRP_Q41_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        {
            int bi = lid & 3, ti = lid >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                uint8 lo_u = vload8(0, ap);
                uint8 hi_u = vload8(0, ap + 8);
                vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = sum_f16x32_pair(lo_u, hi_u);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 bf1_lo = unpack_u8x16_to_f16_b(pk1 & 0x0f0f0f0fu);
                    int8 bf1_hi = unpack_u8x16_to_f16_b((pk1 >> 4) & 0x0f0f0f0fu);
                    GRP_Q41_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) GRP_Q41_STEP2(bi, 1, s01, s11);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    GRP_Q41_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) GRP_Q41_STEP1(bi, 1, s01);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef GRP_Q41_STEP2
#undef GRP_Q41_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0, s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8, s01, s11);
}

/* Indirect grouped Q4_1 / Q4_K x FP16 XMX kernel (tile_m = 32): local_size = 64 (8 subgroups), 128 rows x 32 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_f16_xmx_grouped_slm32(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint  slm_a_lo[4][256];
    __local uint  slm_a_hi[4][256];
    __local float slm_asum[4][32];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 32 ? td.s2 - td.s3 : 32;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0     = ((int)get_group_id(0) * 8 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 16;
    __global const half *dp1 = dp0 + (size_t)nb * 16;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

#define GRP_Q41_32_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
    (a1) = fma(_d1, ws1, fma(_as, wm1, (a1))); \
} while (0)

#define GRP_Q41_32_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int pass = 0; pass < 2; pass++) {
            int idx = pass * 64 + lid;
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                uint8 lo_u = vload8(0, ap);
                uint8 hi_u = vload8(0, ap + 8);
                vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = sum_f16x32_pair(lo_u, hi_u);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 bf1_lo = unpack_u8x16_to_f16_b(pk1 & 0x0f0f0f0fu);
                    int8 bf1_hi = unpack_u8x16_to_f16_b((pk1 >> 4) & 0x0f0f0f0fu);
                    GRP_Q41_32_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) GRP_Q41_32_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) GRP_Q41_32_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) GRP_Q41_32_STEP2(bi, 3, s03, s13);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    GRP_Q41_32_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) GRP_Q41_32_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) GRP_Q41_32_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) GRP_Q41_32_STEP1(bi, 3, s03);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef GRP_Q41_32_STEP2
#undef GRP_Q41_32_STEP1
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
    WRITE_TILE8(0,  s00, s10);
    if (nt_tiles > 1) WRITE_TILE8(8,  s01, s11);
    if (nt_tiles > 2) WRITE_TILE8(16, s02, s12);
    if (nt_tiles > 3) WRITE_TILE8(24, s03, s13);
}

/* Indirect grouped Q4_1 / Q4_K x FP16 XMX kernel (tile_m = 64): local_size = 128 (16 subgroups), 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_1_f16_xmx_grouped_slm64(
    __global const uchar *wqs_base,
    __global const half *wd_base,
    __global float *y,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;

    __local uint  slm_a_lo[4][512];
    __local uint  slm_a_hi[4][512];
    __local float slm_asum[4][64];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0;
    const int tb     = td.s1 + td.s3;
    const int nbt    = td.s2 - td.s3 < 64 ? td.s2 - td.s3 : 64;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0     = ((int)get_group_id(0) * 16 + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);

    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;
    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);
    __global const uint *wp1 = wp0 + (size_t)nb * 32;
    __global const half *dp0 = wd + (size_t)g0 * nb * 16;
    __global const half *dp1 = dp0 + (size_t)nb * 16;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define GRP_Q41_64_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
    (a1) = fma(_d1, ws1, fma(_as, wm1, (a1))); \
} while (0)

#define GRP_Q41_64_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _as = vload8(0, &slm_asum[(bi_idx)][(t_idx) * 8]); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, fma(_as, wm0, (a0))); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                uint8 lo_u = vload8(0, ap);
                uint8 hi_u = vload8(0, ap + 8);
                vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = sum_f16x32_pair(lo_u, hi_u);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
                slm_asum[bi][ti] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    uint4 pk1 = intel_sub_group_block_read4(wp1 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16)));
                    float wm1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    int8 bf1_lo = unpack_u8x16_to_f16_b(pk1 & 0x0f0f0f0fu);
                    int8 bf1_hi = unpack_u8x16_to_f16_b((pk1 >> 4) & 0x0f0f0f0fu);
                    GRP_Q41_64_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) GRP_Q41_64_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) GRP_Q41_64_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) GRP_Q41_64_STEP2(bi, 3, s03, s13);
                    if (nt_tiles > 4) GRP_Q41_64_STEP2(bi, 4, s04, s14);
                    if (nt_tiles > 5) GRP_Q41_64_STEP2(bi, 5, s05, s15);
                    if (nt_tiles > 6) GRP_Q41_64_STEP2(bi, 6, s06, s16);
                    if (nt_tiles > 7) GRP_Q41_64_STEP2(bi, 7, s07, s17);
                }
            } else {
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint4 pk0 = intel_sub_group_block_read4(wp0 + (size_t)b * 32);
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16)));
                    float wm0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)b * 16 + 8)));
                    int8 bf0_lo = unpack_u8x16_to_f16_b(pk0 & 0x0f0f0f0fu);
                    int8 bf0_hi = unpack_u8x16_to_f16_b((pk0 >> 4) & 0x0f0f0f0fu);
                    GRP_Q41_64_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) GRP_Q41_64_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) GRP_Q41_64_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) GRP_Q41_64_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) GRP_Q41_64_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) GRP_Q41_64_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) GRP_Q41_64_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) GRP_Q41_64_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef GRP_Q41_64_STEP2
#undef GRP_Q41_64_STEP1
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

/* ---------- Ternary PTQ1_0 & Walsh-Hadamard kernels for Bonsai ---------- */

/* Repacked PTQ1_0 x FP16 XMX kernel: local_size = 128 (16 subgroups), 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_ptq1_0_f16_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const half * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_a_lo[4][512];
    __local uint slm_a_hi[4][512];

    int wg_t, wg_r;
    ADAPTIVE_SWIZZLE_WG_T_R(wg_t, wg_r, nb);
    SELECT_TASK(wg_r);

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = wg_t * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    const int nb128 = nb >> 2;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 64);
    __global const uint *wp1 = wp0 + (size_t)nb * 16;
    __global const half *dp0 = wd + (size_t)g0 * nb128 * 8;
    __global const half *dp1 = dp0 + (size_t)nb128 * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define PTQ_F16_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define PTQ_F16_STEP1(bi_idx, t_idx, a0) do { \
    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < 256; idx += 128) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                vstore8(vload8(0, ap),     0, &slm_a_lo[bi][qoff]);
                vstore8(vload8(0, ap + 8), 0, &slm_a_hi[bi][qoff]);
            } else if (bi < bk) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)(b0 >> 2) * 8)));
                float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)(b0 >> 2) * 8)));
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint2 pk0 = intel_sub_group_block_read2(wp0 + (size_t)b * 16);
                    uint2 pk1 = intel_sub_group_block_read2(wp1 + (size_t)b * 16);
                    uint4 u0_lo = (uint4)(pk0.s0 & 0x03030303u, pk0.s1 & 0x03030303u, (pk0.s0 >> 2) & 0x03030303u, (pk0.s1 >> 2) & 0x03030303u);
                    uint4 u0_hi = (uint4)((pk0.s0 >> 4) & 0x03030303u, (pk0.s1 >> 4) & 0x03030303u, (pk0.s0 >> 6) & 0x03030303u, (pk0.s1 >> 6) & 0x03030303u);
                    uint4 u1_lo = (uint4)(pk1.s0 & 0x03030303u, pk1.s1 & 0x03030303u, (pk1.s0 >> 2) & 0x03030303u, (pk1.s1 >> 2) & 0x03030303u);
                    uint4 u1_hi = (uint4)((pk1.s0 >> 4) & 0x03030303u, (pk1.s1 >> 4) & 0x03030303u, (pk1.s0 >> 6) & 0x03030303u, (pk1.s1 >> 6) & 0x03030303u);
                    int8 bf0_lo = unpack_s8x16_to_f16_b((u0_lo + 0x7f7f7f7fu) ^ 0x80808080u);
                    int8 bf0_hi = unpack_s8x16_to_f16_b((u0_hi + 0x7f7f7f7fu) ^ 0x80808080u);
                    int8 bf1_lo = unpack_s8x16_to_f16_b((u1_lo + 0x7f7f7f7fu) ^ 0x80808080u);
                    int8 bf1_hi = unpack_s8x16_to_f16_b((u1_hi + 0x7f7f7f7fu) ^ 0x80808080u);
                    PTQ_F16_STEP2(bi, 0, s00, s10);
                    if (nt_tiles > 1) PTQ_F16_STEP2(bi, 1, s01, s11);
                    if (nt_tiles > 2) PTQ_F16_STEP2(bi, 2, s02, s12);
                    if (nt_tiles > 3) PTQ_F16_STEP2(bi, 3, s03, s13);
                    if (nt_tiles > 4) PTQ_F16_STEP2(bi, 4, s04, s14);
                    if (nt_tiles > 5) PTQ_F16_STEP2(bi, 5, s05, s15);
                    if (nt_tiles > 6) PTQ_F16_STEP2(bi, 6, s06, s16);
                    if (nt_tiles > 7) PTQ_F16_STEP2(bi, 7, s07, s17);
                }
            } else {
                float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)(b0 >> 2) * 8)));
                for (int bi = 0; bi < bk; bi++) {
                    const int b = b0 + bi;
                    uint2 pk0 = intel_sub_group_block_read2(wp0 + (size_t)b * 16);
                    uint4 u0_lo = (uint4)(pk0.s0 & 0x03030303u, pk0.s1 & 0x03030303u, (pk0.s0 >> 2) & 0x03030303u, (pk0.s1 >> 2) & 0x03030303u);
                    uint4 u0_hi = (uint4)((pk0.s0 >> 4) & 0x03030303u, (pk0.s1 >> 4) & 0x03030303u, (pk0.s0 >> 6) & 0x03030303u, (pk0.s1 >> 6) & 0x03030303u);
                    int8 bf0_lo = unpack_s8x16_to_f16_b((u0_lo + 0x7f7f7f7fu) ^ 0x80808080u);
                    int8 bf0_hi = unpack_s8x16_to_f16_b((u0_hi + 0x7f7f7f7fu) ^ 0x80808080u);
                    PTQ_F16_STEP1(bi, 0, s00);
                    if (nt_tiles > 1) PTQ_F16_STEP1(bi, 1, s01);
                    if (nt_tiles > 2) PTQ_F16_STEP1(bi, 2, s02);
                    if (nt_tiles > 3) PTQ_F16_STEP1(bi, 3, s03);
                    if (nt_tiles > 4) PTQ_F16_STEP1(bi, 4, s04);
                    if (nt_tiles > 5) PTQ_F16_STEP1(bi, 5, s05);
                    if (nt_tiles > 6) PTQ_F16_STEP1(bi, 6, s06);
                    if (nt_tiles > 7) PTQ_F16_STEP1(bi, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef PTQ_F16_STEP2
#undef PTQ_F16_STEP1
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

/* Repacked PTQ1_0 x F32 split-FP16 XMX kernel: local_size = 128, 256 rows x 64 tokens per WG. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_ptq1_0_f32_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const float * restrict A,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int ld_a, int n_tok)
{
    __local uint slm_ahi_lo[2][512];
    __local uint slm_ahi_hi[2][512];
    __local uint slm_alo_lo[2][512];
    __local uint slm_alo_hi[2][512];

    SELECT_TASK((int)get_group_id(0));

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = (int)get_group_id(1) * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    const int nb128 = nb >> 2;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 64);
    __global const uint *wp1 = wp0 + (size_t)nb * 16;
    __global const half *dp0 = wd + (size_t)g0 * nb128 * 8;
    __global const half *dp1 = dp0 + (size_t)nb128 * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

#define PTQ_F32_STEP2(bi_idx, t_idx, a0, a1) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf1_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf1_hi, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf1_lo, _d1); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf1_hi, _d1); \
    (a0) = fma(_d0, ws0, (a0)); \
    (a1) = fma(_d1, ws1, (a1)); \
} while (0)

#define PTQ_F32_STEP1(bi_idx, t_idx, a0) do { \
    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[(bi_idx)][(t_idx) << 6])); \
    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[(bi_idx)][(t_idx) << 6])); \
    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[(bi_idx)][(t_idx) << 6])); \
    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0); \
    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0); \
    (a0) = fma(_d0, ws0, (a0)); \
} while (0)

    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int bk = nb - b0 < 2 ? nb - b0 : 2;
        int bi = lid & 1, ti = lid >> 1;
        int tile = ti >> 3, tm = ti & 7;
        int qoff = (tile << 6) | (tm << 3);
        if (bi < bk && ti < nbt) {
            __global const float *ap = A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32;
            LOAD_F32_SPLIT_SLM(ap, bi, qoff);
        } else if (bi < bk) {
            ZERO_F32_SPLIT_SLM(bi, qoff);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)(b0 >> 2) * 8)));
                float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)(b0 >> 2) * 8)));
                for (int bi2 = 0; bi2 < bk; bi2++) {
                    const int b = b0 + bi2;
                    uint2 pk0 = intel_sub_group_block_read2(wp0 + (size_t)b * 16);
                    uint2 pk1 = intel_sub_group_block_read2(wp1 + (size_t)b * 16);
                    uint4 u0_lo = (uint4)(pk0.s0 & 0x03030303u, pk0.s1 & 0x03030303u, (pk0.s0 >> 2) & 0x03030303u, (pk0.s1 >> 2) & 0x03030303u);
                    uint4 u0_hi = (uint4)((pk0.s0 >> 4) & 0x03030303u, (pk0.s1 >> 4) & 0x03030303u, (pk0.s0 >> 6) & 0x03030303u, (pk0.s1 >> 6) & 0x03030303u);
                    uint4 u1_lo = (uint4)(pk1.s0 & 0x03030303u, pk1.s1 & 0x03030303u, (pk1.s0 >> 2) & 0x03030303u, (pk1.s1 >> 2) & 0x03030303u);
                    uint4 u1_hi = (uint4)((pk1.s0 >> 4) & 0x03030303u, (pk1.s1 >> 4) & 0x03030303u, (pk1.s0 >> 6) & 0x03030303u, (pk1.s1 >> 6) & 0x03030303u);
                    int8 bf0_lo = unpack_s8x16_to_f16_b((u0_lo + 0x7f7f7f7fu) ^ 0x80808080u);
                    int8 bf0_hi = unpack_s8x16_to_f16_b((u0_hi + 0x7f7f7f7fu) ^ 0x80808080u);
                    int8 bf1_lo = unpack_s8x16_to_f16_b((u1_lo + 0x7f7f7f7fu) ^ 0x80808080u);
                    int8 bf1_hi = unpack_s8x16_to_f16_b((u1_hi + 0x7f7f7f7fu) ^ 0x80808080u);
                    PTQ_F32_STEP2(bi2, 0, s00, s10);
                    if (nt_tiles > 1) PTQ_F32_STEP2(bi2, 1, s01, s11);
                    if (nt_tiles > 2) PTQ_F32_STEP2(bi2, 2, s02, s12);
                    if (nt_tiles > 3) PTQ_F32_STEP2(bi2, 3, s03, s13);
                    if (nt_tiles > 4) PTQ_F32_STEP2(bi2, 4, s04, s14);
                    if (nt_tiles > 5) PTQ_F32_STEP2(bi2, 5, s05, s15);
                    if (nt_tiles > 6) PTQ_F32_STEP2(bi2, 6, s06, s16);
                    if (nt_tiles > 7) PTQ_F32_STEP2(bi2, 7, s07, s17);
                }
            } else {
                float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)(b0 >> 2) * 8)));
                for (int bi2 = 0; bi2 < bk; bi2++) {
                    const int b = b0 + bi2;
                    uint2 pk0 = intel_sub_group_block_read2(wp0 + (size_t)b * 16);
                    uint4 u0_lo = (uint4)(pk0.s0 & 0x03030303u, pk0.s1 & 0x03030303u, (pk0.s0 >> 2) & 0x03030303u, (pk0.s1 >> 2) & 0x03030303u);
                    uint4 u0_hi = (uint4)((pk0.s0 >> 4) & 0x03030303u, (pk0.s1 >> 4) & 0x03030303u, (pk0.s0 >> 6) & 0x03030303u, (pk0.s1 >> 6) & 0x03030303u);
                    int8 bf0_lo = unpack_s8x16_to_f16_b((u0_lo + 0x7f7f7f7fu) ^ 0x80808080u);
                    int8 bf0_hi = unpack_s8x16_to_f16_b((u0_hi + 0x7f7f7f7fu) ^ 0x80808080u);
                    PTQ_F32_STEP1(bi2, 0, s00);
                    if (nt_tiles > 1) PTQ_F32_STEP1(bi2, 1, s01);
                    if (nt_tiles > 2) PTQ_F32_STEP1(bi2, 2, s02);
                    if (nt_tiles > 3) PTQ_F32_STEP1(bi2, 3, s03);
                    if (nt_tiles > 4) PTQ_F32_STEP1(bi2, 4, s04);
                    if (nt_tiles > 5) PTQ_F32_STEP1(bi2, 5, s05);
                    if (nt_tiles > 6) PTQ_F32_STEP1(bi2, 6, s06);
                    if (nt_tiles > 7) PTQ_F32_STEP1(bi2, 7, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef PTQ_F32_STEP2
#undef PTQ_F32_STEP1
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

#undef LOAD_F32_SPLIT_SLM
#undef LOAD_F32_SPLIT_SLM_SUM
#undef ZERO_F32_SPLIT_SLM

/* Normalized Walsh-Hadamard block transform on FP16 or F32 activations, with optional GDN grouped head permutation.
 * local_size = 256, groupCountX = width / block_size, groupCountY = n_tok. block_size <= 4096, power of 2. */

/* Repacked PTQ1_0 x Q8_128 INT8 XMX kernel: local_size = 128, 256 rows x 64 tokens per WG.
 * Unpacks 2-bit ternary weights directly to int8 {-1,0,+1} for i8*i8 DPAS (2x peak XMX vs FP16),
 * chaining 4 mad_k32 calls (k=128) into int8 (int32x8) accumulators before a single float8 scale FMA. */
#define UNPACK_PTQ1_0_I8(pk) as_int8((uint8)( \
    (uint4)((pk).s0 & 0x03030303u, (pk).s1 & 0x03030303u, ((pk).s0 >> 2) & 0x03030303u, ((pk).s1 >> 2) & 0x03030303u) + 0x7f7f7f7fu, \
    (uint4)(((pk).s0 >> 4) & 0x03030303u, ((pk).s1 >> 4) & 0x03030303u, ((pk).s0 >> 6) & 0x03030303u, ((pk).s1 >> 6) & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u)

#define PTQ_I8_MAD_PAIR(bi_idx, tA, tB, a0, b0v, a1, b1v) do { \
    int8 _q0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(tA) << 6])); \
    int8 _q1 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(tB) << 6])); \
    (a0)  = intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb0, (a0)); \
    (b0v) = intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb1, (b0v)); \
    (a1)  = intel_sub_group_i8_i8_matrix_mad_k32(_q1, wb0, (a1)); \
    (b1v) = intel_sub_group_i8_i8_matrix_mad_k32(_q1, wb1, (b1v)); \
} while (0)

#define PTQ_I8_MAD1(bi_idx, t_idx, a0) do { \
    int8 _q = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[(bi_idx)][(t_idx) << 6])); \
    (a0) = intel_sub_group_i8_i8_matrix_mad_k32(_q, wb0, (a0)); \
} while (0)

#define PTQ_SCALE_PAIR(bi128_idx, tA, tB, a0, b0v, a1, b1v, sA0, sB0, sA1, sB1) do { \
    float8 _da0 = vload8(0, &slm_d[(bi128_idx)][(tA) * 8]); \
    float8 _da1 = vload8(0, &slm_d[(bi128_idx)][(tB) * 8]); \
    (sA0) = fma(convert_float8(a0),  _da0 * ws0, (sA0)); \
    (sB0) = fma(convert_float8(b0v), _da0 * ws1, (sB0)); \
    (sA1) = fma(convert_float8(a1),  _da1 * ws0, (sA1)); \
    (sB1) = fma(convert_float8(b1v), _da1 * ws1, (sB1)); \
} while (0)

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_ptq1_0_q8_xmx_slm64(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const uchar * restrict qa_bytes,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[8][512];
    __local float slm_d[2][64];

    int wg_t, wg_r;
    ADAPTIVE_SWIZZLE_WG_T_R(wg_t, wg_r, nb);
    SELECT_TASK(wg_r);

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * 16 + sg_id) * 2;
    const int tb    = wg_t * 64;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;

    const int nb128 = nb >> 2;
    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 64);
    __global const uint *wp1 = wp0 + (size_t)nb * 16;
    __global const half *dp0 = wd + (size_t)g0 * nb128 * 8;
    __global const half *dp1 = dp0 + (size_t)nb128 * 8;

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

    const int slm_tile_lim = nt_tiles << 5;
    for (int b128 = 0; b128 < nb128; b128 += 2) {
        const int bk128 = nb128 - b128 < 2 ? 1 : 2;
        {
            int bi128 = lid >> 6, ti = lid & 63;
            slm_d[bi128][ti] = (bi128 < bk128 && ti < nbt)
                ? *(__global const float *)(qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b128 + bi128) * 132)
                : 0.0f;
        }
        const int slm_lim = bk128 * slm_tile_lim;
        for (int idx = lid; idx < slm_lim; idx += 128) {
            int bi_tot = idx & 7, ti = idx >> 3;
            int bi128 = (bk128 == 2) ? (bi_tot >> 2) : 0;
            int bi    = (bk128 == 2) ? (bi_tot & 3)  : (idx & 3);
            if (bk128 == 1) ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b128 + bi128) * 132;
                uint8 qu = vload8(0, (__global const uint *)(ab + 4 + bi * 32));
                vstore8(qu, 0, &slm_q[(bi128 << 2) + bi][qoff]);
            } else {
                vstore8((uint8)0, 0, &slm_q[(bi128 << 2) + bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi128 = 0; bi128 < bk128; bi128++) {
                    const int cur128 = b128 + bi128;
                    const int qbase = bi128 << 2;
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)cur128 * 8)));
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp1 + (size_t)cur128 * 8)));
                    int8 a00 = 0, a01 = 0, a02 = 0, a03 = 0, a04 = 0, a05 = 0, a06 = 0, a07 = 0;
                    int8 a10 = 0, a11 = 0, a12 = 0, a13 = 0, a14 = 0, a15 = 0, a16 = 0, a17 = 0;
                    if (nt_tiles == 8) {
                        for (int bi = 0; bi < 4; bi++) {
                            const int b = (cur128 << 2) + bi;
                            uint2 pk0 = intel_sub_group_block_read2(wp0 + (size_t)b * 16);
                            uint2 pk1 = intel_sub_group_block_read2(wp1 + (size_t)b * 16);
                            int8 wb0 = UNPACK_PTQ1_0_I8(pk0);
                            int8 wb1 = UNPACK_PTQ1_0_I8(pk1);
                            PTQ_I8_MAD_PAIR(qbase + bi, 0, 1, a00, a10, a01, a11);
                            PTQ_I8_MAD_PAIR(qbase + bi, 2, 3, a02, a12, a03, a13);
                            PTQ_I8_MAD_PAIR(qbase + bi, 4, 5, a04, a14, a05, a15);
                            PTQ_I8_MAD_PAIR(qbase + bi, 6, 7, a06, a16, a07, a17);
                        }
                        PTQ_SCALE_PAIR(bi128, 0, 1, a00, a10, a01, a11, s00, s10, s01, s11);
                        PTQ_SCALE_PAIR(bi128, 2, 3, a02, a12, a03, a13, s02, s12, s03, s13);
                        PTQ_SCALE_PAIR(bi128, 4, 5, a04, a14, a05, a15, s04, s14, s05, s15);
                        PTQ_SCALE_PAIR(bi128, 6, 7, a06, a16, a07, a17, s06, s16, s07, s17);
                    } else {
                        for (int bi = 0; bi < 4; bi++) {
                            const int b = (cur128 << 2) + bi;
                            uint2 pk0 = intel_sub_group_block_read2(wp0 + (size_t)b * 16);
                            uint2 pk1 = intel_sub_group_block_read2(wp1 + (size_t)b * 16);
                            int8 wb0 = UNPACK_PTQ1_0_I8(pk0);
                            int8 wb1 = UNPACK_PTQ1_0_I8(pk1);
                            if (nt_tiles >= 2) PTQ_I8_MAD_PAIR(qbase + bi, 0, 1, a00, a10, a01, a11);
                            else {
                                int8 _q0 = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[qbase + bi][0]));
                                a00 = intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb0, a00);
                                a10 = intel_sub_group_i8_i8_matrix_mad_k32(_q0, wb1, a10);
                            }
                            if (nt_tiles > 2) PTQ_I8_MAD_PAIR(qbase + bi, 2, 3, a02, a12, a03, a13);
                            if (nt_tiles > 4) PTQ_I8_MAD_PAIR(qbase + bi, 4, 5, a04, a14, a05, a15);
                            if (nt_tiles > 6) PTQ_I8_MAD_PAIR(qbase + bi, 6, 7, a06, a16, a07, a17);
                        }
                        if (nt_tiles >= 2) PTQ_SCALE_PAIR(bi128, 0, 1, a00, a10, a01, a11, s00, s10, s01, s11);
                        else {
                            float8 _da0 = vload8(0, &slm_d[bi128][0]);
                            s00 = fma(convert_float8(a00), _da0 * ws0, s00);
                            s10 = fma(convert_float8(a10), _da0 * ws1, s10);
                        }
                        if (nt_tiles > 2) { float8 _d = vload8(0, &slm_d[bi128][16]); s02 = fma(convert_float8(a02), _d * ws0, s02); s12 = fma(convert_float8(a12), _d * ws1, s12); }
                        if (nt_tiles > 3) { float8 _d = vload8(0, &slm_d[bi128][24]); s03 = fma(convert_float8(a03), _d * ws0, s03); s13 = fma(convert_float8(a13), _d * ws1, s13); }
                        if (nt_tiles > 4) { float8 _d = vload8(0, &slm_d[bi128][32]); s04 = fma(convert_float8(a04), _d * ws0, s04); s14 = fma(convert_float8(a14), _d * ws1, s14); }
                        if (nt_tiles > 5) { float8 _d = vload8(0, &slm_d[bi128][40]); s05 = fma(convert_float8(a05), _d * ws0, s05); s15 = fma(convert_float8(a15), _d * ws1, s15); }
                        if (nt_tiles > 6) { float8 _d = vload8(0, &slm_d[bi128][48]); s06 = fma(convert_float8(a06), _d * ws0, s06); s16 = fma(convert_float8(a16), _d * ws1, s16); }
                        if (nt_tiles > 7) { float8 _d = vload8(0, &slm_d[bi128][56]); s07 = fma(convert_float8(a07), _d * ws0, s07); s17 = fma(convert_float8(a17), _d * ws1, s17); }
                    }
                }
            } else {
                for (int bi128 = 0; bi128 < bk128; bi128++) {
                    const int cur128 = b128 + bi128;
                    const int qbase = bi128 << 2;
                    float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp0 + (size_t)cur128 * 8)));
                    int8 a00 = 0, a01 = 0, a02 = 0, a03 = 0, a04 = 0, a05 = 0, a06 = 0, a07 = 0;
                    for (int bi = 0; bi < 4; bi++) {
                        const int b = (cur128 << 2) + bi;
                        uint2 pk0 = intel_sub_group_block_read2(wp0 + (size_t)b * 16);
                        int8 wb0 = UNPACK_PTQ1_0_I8(pk0);
                        PTQ_I8_MAD1(qbase + bi, 0, a00);
                        if (nt_tiles > 1) PTQ_I8_MAD1(qbase + bi, 1, a01);
                        if (nt_tiles > 2) PTQ_I8_MAD1(qbase + bi, 2, a02);
                        if (nt_tiles > 3) PTQ_I8_MAD1(qbase + bi, 3, a03);
                        if (nt_tiles > 4) PTQ_I8_MAD1(qbase + bi, 4, a04);
                        if (nt_tiles > 5) PTQ_I8_MAD1(qbase + bi, 5, a05);
                        if (nt_tiles > 6) PTQ_I8_MAD1(qbase + bi, 6, a06);
                        if (nt_tiles > 7) PTQ_I8_MAD1(qbase + bi, 7, a07);
                    }
                    s00 = fma(convert_float8(a00), vload8(0, &slm_d[bi128][0]) * ws0, s00);
                    if (nt_tiles > 1) s01 = fma(convert_float8(a01), vload8(0, &slm_d[bi128][ 8]) * ws0, s01);
                    if (nt_tiles > 2) s02 = fma(convert_float8(a02), vload8(0, &slm_d[bi128][16]) * ws0, s02);
                    if (nt_tiles > 3) s03 = fma(convert_float8(a03), vload8(0, &slm_d[bi128][24]) * ws0, s03);
                    if (nt_tiles > 4) s04 = fma(convert_float8(a04), vload8(0, &slm_d[bi128][32]) * ws0, s04);
                    if (nt_tiles > 5) s05 = fma(convert_float8(a05), vload8(0, &slm_d[bi128][40]) * ws0, s05);
                    if (nt_tiles > 6) s06 = fma(convert_float8(a06), vload8(0, &slm_d[bi128][48]) * ws0, s06);
                    if (nt_tiles > 7) s07 = fma(convert_float8(a07), vload8(0, &slm_d[bi128][56]) * ws0, s07);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef PTQ_I8_MAD_PAIR
#undef PTQ_I8_MAD1
#undef PTQ_SCALE_PAIR
#undef UNPACK_PTQ1_0_I8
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

/* Zero-SLM subgroup-16 Walsh-Hadamard 128 + Q8_128 quantization helper.
 * Each of 16 lanes holds 8 contiguous elements (float8). */

#define UNPACK_PTQ1_0_I8(pk) as_int8((uint8)( \
    (uint4)((pk).s0 & 0x03030303u, (pk).s1 & 0x03030303u, ((pk).s0 >> 2) & 0x03030303u, ((pk).s1 >> 2) & 0x03030303u) + 0x7f7f7f7fu, \
    (uint4)(((pk).s0 >> 4) & 0x03030303u, ((pk).s1 >> 4) & 0x03030303u, ((pk).s0 >> 6) & 0x03030303u, ((pk).s1 >> 6) & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_ptq1_0_q8_gate_up_silu_had128(
    __global const uchar *wqs_gate, __global const half *wd_gate,
    __global const uchar *wqs_up,   __global const half *wd_up,
    __global const uchar * restrict qa_bytes,
    __global uchar * restrict dst_qa,
    __global const char * restrict sign,
    int qstride_in_bytes, int qstride_out_bytes,
    int n_tok, int nb, int FF, int act_type)
{
    __local union {
        struct {
            uint  q[8][512];
            float d[2][64];
        } k;
        float act[32][128];
    } slm;

    const int wg_t = (int)get_group_id(0);
    const int wg_r = (int)get_group_id(1);
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = wg_r * 16 + sg_id;
    const int tb    = wg_t * 64;
    const int valid_g0 = (g0 * 8 < FF);
    const int nbt = n_tok - tb < 64 ? n_tok - tb : 64;
    const int nt_tiles = (nbt + 7) >> 3;
    const int nb128 = nb >> 2;

    __global const uint *wpg = (__global const uint *)(wqs_gate + (size_t)g0 * nb * 64);
    __global const half *dpg = wd_gate + (size_t)g0 * nb128 * 8;
    __global const uint *wpu = (__global const uint *)(wqs_up   + (size_t)g0 * nb * 64);
    __global const half *dpu = wd_up   + (size_t)g0 * nb128 * 8;

    float8 sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f, sg4 = 0.0f, sg5 = 0.0f, sg6 = 0.0f, sg7 = 0.0f;
    float8 su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f, su4 = 0.0f, su5 = 0.0f, su6 = 0.0f, su7 = 0.0f;

#define PTQ_GU_MAD1(bi_idx, t_idx, ag, au) do { \
    int8 _q = as_int8(intel_sub_group_block_read8((__local const uint *)&slm.k.q[(bi_idx)][(t_idx) << 6])); \
    (ag) = intel_sub_group_i8_i8_matrix_mad_k32(_q, wbg, (ag)); \
    (au) = intel_sub_group_i8_i8_matrix_mad_k32(_q, wbu, (au)); \
} while (0)
#define PTQ_GU_SCALE1(bi128_idx, t_idx, ag, au, sgv, suv) do { \
    float8 _da = vload8(0, &slm.k.d[(bi128_idx)][(t_idx) * 8]); \
    (sgv) = fma(convert_float8(ag), _da * wsg, (sgv)); \
    (suv) = fma(convert_float8(au), _da * wsu, (suv)); \
} while (0)

    const int slm_tile_lim = nt_tiles << 5;
    for (int b128 = 0; b128 < nb128; b128 += 2) {
        const int bk128 = nb128 - b128 < 2 ? 1 : 2;
        {
            int bi128 = lid >> 6, ti = lid & 63;
            slm.k.d[bi128][ti] = (bi128 < bk128 && ti < nbt)
                ? *(__global const float *)(qa_bytes + (size_t)(tb + ti) * qstride_in_bytes + (size_t)(b128 + bi128) * 132)
                : 0.0f;
        }
        const int slm_lim = bk128 * slm_tile_lim;
        for (int idx = lid; idx < slm_lim; idx += 128) {
            int bi_tot = idx & 7, ti = idx >> 3;
            int bi128 = (bk128 == 2) ? (bi_tot >> 2) : 0;
            int bi    = (bk128 == 2) ? (bi_tot & 3)  : (idx & 3);
            if (bk128 == 1) ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_in_bytes + (size_t)(b128 + bi128) * 132;
                uint8 qu = vload8(0, (__global const uint *)(ab + 4 + bi * 32));
                vstore8(qu, 0, &slm.k.q[(bi128 << 2) + bi][qoff]);
            } else {
                vstore8((uint8)0, 0, &slm.k.q[(bi128 << 2) + bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi128 = 0; bi128 < bk128; bi128++) {
                const int cur128 = b128 + bi128;
                const int qbase = bi128 << 2;
                float wsg = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpg + (size_t)cur128 * 8)));
                float wsu = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dpu + (size_t)cur128 * 8)));
                int8 ag0 = 0, ag1 = 0, ag2 = 0, ag3 = 0, ag4 = 0, ag5 = 0, ag6 = 0, ag7 = 0;
                int8 au0 = 0, au1 = 0, au2 = 0, au3 = 0, au4 = 0, au5 = 0, au6 = 0, au7 = 0;
                if (nt_tiles == 8) {
                    for (int bi = 0; bi < 4; bi++) {
                        const int b = (cur128 << 2) + bi;
                        int8 wbg = UNPACK_PTQ1_0_I8(intel_sub_group_block_read2(wpg + (size_t)b * 16));
                        int8 wbu = UNPACK_PTQ1_0_I8(intel_sub_group_block_read2(wpu + (size_t)b * 16));
                        PTQ_GU_MAD1(qbase + bi, 0, ag0, au0); PTQ_GU_MAD1(qbase + bi, 1, ag1, au1);
                        PTQ_GU_MAD1(qbase + bi, 2, ag2, au2); PTQ_GU_MAD1(qbase + bi, 3, ag3, au3);
                        PTQ_GU_MAD1(qbase + bi, 4, ag4, au4); PTQ_GU_MAD1(qbase + bi, 5, ag5, au5);
                        PTQ_GU_MAD1(qbase + bi, 6, ag6, au6); PTQ_GU_MAD1(qbase + bi, 7, ag7, au7);
                    }
                    PTQ_GU_SCALE1(bi128, 0, ag0, au0, sg0, su0); PTQ_GU_SCALE1(bi128, 1, ag1, au1, sg1, su1);
                    PTQ_GU_SCALE1(bi128, 2, ag2, au2, sg2, su2); PTQ_GU_SCALE1(bi128, 3, ag3, au3, sg3, su3);
                    PTQ_GU_SCALE1(bi128, 4, ag4, au4, sg4, su4); PTQ_GU_SCALE1(bi128, 5, ag5, au5, sg5, su5);
                    PTQ_GU_SCALE1(bi128, 6, ag6, au6, sg6, su6); PTQ_GU_SCALE1(bi128, 7, ag7, au7, sg7, su7);
                } else {
                    for (int bi = 0; bi < 4; bi++) {
                        const int b = (cur128 << 2) + bi;
                        int8 wbg = UNPACK_PTQ1_0_I8(intel_sub_group_block_read2(wpg + (size_t)b * 16));
                        int8 wbu = UNPACK_PTQ1_0_I8(intel_sub_group_block_read2(wpu + (size_t)b * 16));
                        PTQ_GU_MAD1(qbase + bi, 0, ag0, au0);
                        if (nt_tiles > 1) PTQ_GU_MAD1(qbase + bi, 1, ag1, au1);
                        if (nt_tiles > 2) PTQ_GU_MAD1(qbase + bi, 2, ag2, au2);
                        if (nt_tiles > 3) PTQ_GU_MAD1(qbase + bi, 3, ag3, au3);
                        if (nt_tiles > 4) PTQ_GU_MAD1(qbase + bi, 4, ag4, au4);
                        if (nt_tiles > 5) PTQ_GU_MAD1(qbase + bi, 5, ag5, au5);
                        if (nt_tiles > 6) PTQ_GU_MAD1(qbase + bi, 6, ag6, au6);
                        if (nt_tiles > 7) PTQ_GU_MAD1(qbase + bi, 7, ag7, au7);
                    }
                    PTQ_GU_SCALE1(bi128, 0, ag0, au0, sg0, su0);
                    if (nt_tiles > 1) PTQ_GU_SCALE1(bi128, 1, ag1, au1, sg1, su1);
                    if (nt_tiles > 2) PTQ_GU_SCALE1(bi128, 2, ag2, au2, sg2, su2);
                    if (nt_tiles > 3) PTQ_GU_SCALE1(bi128, 3, ag3, au3, sg3, su3);
                    if (nt_tiles > 4) PTQ_GU_SCALE1(bi128, 4, ag4, au4, sg4, su4);
                    if (nt_tiles > 5) PTQ_GU_SCALE1(bi128, 5, ag5, au5, sg5, su5);
                    if (nt_tiles > 6) PTQ_GU_SCALE1(bi128, 6, ag6, au6, sg6, su6);
                    if (nt_tiles > 7) PTQ_GU_SCALE1(bi128, 7, ag7, au7, sg7, su7);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#undef PTQ_GU_MAD1
#undef PTQ_GU_SCALE1
#undef UNPACK_PTQ1_0_I8

    const int col = sg_id * 8 + lane;
    const int col_global = wg_r * 128 + col;
    const float sgn = (sign && col_global < FF) ? (float)sign[col_global] : 1.0f;

#define STORE_ACT_TILE(t_off, vg, vu) do { \
    float8 _a = valid_g0 ? (act_mul8((vg), (vu), act_type) * sgn) : (float8)0.0f; \
    slm.act[(t_off) + 0][col] = _a.s0; slm.act[(t_off) + 1][col] = _a.s1; \
    slm.act[(t_off) + 2][col] = _a.s2; slm.act[(t_off) + 3][col] = _a.s3; \
    slm.act[(t_off) + 4][col] = _a.s4; slm.act[(t_off) + 5][col] = _a.s5; \
    slm.act[(t_off) + 6][col] = _a.s6; slm.act[(t_off) + 7][col] = _a.s7; \
} while (0)

    /* Half 0: tokens 0..31 */
    STORE_ACT_TILE( 0, sg0, su0);
    if (nt_tiles > 1) STORE_ACT_TILE( 8, sg1, su1);
    if (nt_tiles > 2) STORE_ACT_TILE(16, sg2, su2);
    if (nt_tiles > 3) STORE_ACT_TILE(24, sg3, su3);
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const int lim0 = nbt < 32 ? nbt : 32;
        for (int t = sg_id; t < lim0; t += 16) {
            float8 v0 = vload8(0, &slm.act[t][lane * 16]);
            float8 v1 = vload8(1, &slm.act[t][lane * 16]);
            __global uchar *dp = dst_qa + (size_t)(tb + t) * qstride_out_bytes + (size_t)wg_r * 132;
            had128_sg8_q8_128(v0, v1, lane, dp);
        }
    }
    if (nbt > 32) {
        barrier(CLK_LOCAL_MEM_FENCE);
        STORE_ACT_TILE( 0, sg4, su4);
        if (nt_tiles > 5) STORE_ACT_TILE( 8, sg5, su5);
        if (nt_tiles > 6) STORE_ACT_TILE(16, sg6, su6);
        if (nt_tiles > 7) STORE_ACT_TILE(24, sg7, su7);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int lim1 = nbt - 32;
        for (int t = sg_id; t < lim1; t += 16) {
            float8 v0 = vload8(0, &slm.act[t][lane * 16]);
            float8 v1 = vload8(1, &slm.act[t][lane * 16]);
            __global uchar *dp = dst_qa + (size_t)(tb + 32 + t) * qstride_out_bytes + (size_t)wg_r * 132;
            had128_sg8_q8_128(v0, v1, lane, dp);
        }
    }
#undef STORE_ACT_TILE
}

