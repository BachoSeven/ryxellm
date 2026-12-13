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

static inline void store_q8_block_4x8(float v0, float v1, float v2, float v3, int lane, __global uchar *out_bytes) {
    float lmax = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
    float d    = sub_group_reduce_max(lmax) / 127.0f;
    float id   = d != 0.0f ? (1.0f / d) : 0.0f;
    char q0 = convert_char_rte(v0 * id);
    char q1 = convert_char_rte(v1 * id);
    char q2 = convert_char_rte(v2 * id);
    char q3 = convert_char_rte(v3 * id);
    int sig = sub_group_reduce_add((int)q0 + (int)q1 + (int)q2 + (int)q3);
    out_bytes[6 +      lane] = as_uchar(q0);
    out_bytes[6 +  8 + lane] = as_uchar(q1);
    out_bytes[6 + 16 + lane] = as_uchar(q2);
    out_bytes[6 + 24 + lane] = as_uchar(q3);
    if (lane == 0) {
        *(__global float *)out_bytes       = d;
        *(__global short *)(out_bytes + 4) = (short)sig;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void rmsnorm_quant(
    __global const float *x, int ldx,
    __global const float *w,
    __global uchar *qa_bytes, int qstride_bytes,
    int n_tok, int E, float eps, __global float *norm_out)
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
        if (norm_out) vstore4(v, 0, norm_out + (size_t)tok * E + i);
        store_q8_block4(v, lane, qbase + (size_t)b * 40);
    }
}

__kernel void head_softcap(__global float *logits, int vocab, int n_tok, float cap) {
    const int r = (int)get_global_id(0), t = (int)get_global_id(1);
    if (r < vocab && t < n_tok) {
        const size_t i = (size_t)t * vocab + r;
        logits[i] = cap * tanh(logits[i] / cap);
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
__kernel void fused_add_rmsnorm_q8(
    __global float *x, int ldx,
    __global const float *res, int ld_res,
    __global const float *post_w,
    __global const float *next_w,
    __global uchar *qa_bytes, int qstride_bytes,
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

    float inv_rms_res = 1.0f;
    if (post_w) {
        float sum_res = 0.0f;
        for (int i = lid * 4; i < E; i += 256) {
            float4 v = vload4(0, rt + i);
            sum_res += dot(v, v);
        }
        inv_rms_res = rsqrt(reduce_wg_sum64(sum_res, sg_id, lane, slm_sum) / (float)E + eps);
    }

    float sum_x = 0.0f;
    for (int i = lid * 4; i < E; i += 256) {
        float4 rn = post_w ? (vload4(0, rt + i) * inv_rms_res) * vload4(0, post_w + i) : vload4(0, rt + i);
        float4 xn = (vload4(0, xt + i) + rn) * out_scale;
        vstore4(xn, 0, xt + i);
        sum_x += dot(xn, xn);
    }
    float inv_rms_x = rsqrt(reduce_wg_sum64(sum_x, sg_id, lane, slm_sum) / (float)E + eps);

    for (int b = sg_id; b < (E >> 5); b += 8) {
        int i = (b << 5) + lane * 4;
        float4 v = vload4(0, xt + i) * inv_rms_x * (next_w ? vload4(0, next_w + i) : (float4)1.0f);
        store_q8_block4(v, lane, qa_bytes + (size_t)tok * qstride_bytes + (size_t)b * 40);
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

    if (D == 64) {
        for (int h = sg_id; h < H; h += 8) {
            __global float *qh = q + (size_t)tok * ld_q + (size_t)h * D;
            int i0 = lane * 4, i1 = i0 + 32;
            float4 x0 = vload4(0, qh + i0);
            float4 x1 = vload4(0, qh + i1);
            if (q_norm) {
                float4 s2 = fma(x0, x0, x1 * x1);
                float sum = s2.s0 + s2.s1 + s2.s2 + s2.s3;
                float inv_rms = 1.0f / sqrt(sub_group_reduce_add(sum) * inv_d + eps);
                x0 = (x0 * inv_rms) * vload4(0, q_norm + i0);
                x1 = (x1 * inv_rms) * vload4(0, q_norm + i1);
            }
            if (rd == D) {
                float4 a  = (float)p * vload4(0, ifreq + i0);
                float4 cs = cos(a);
                float4 sn = sin(a);
                vstore4(fma(x0, cs, -x1 * sn), 0, qh + i0);
                vstore4(fma(x0, sn,  x1 * cs), 0, qh + i1);
            } else {
                vstore4(x0, 0, qh + i0);
                vstore4(x1, 0, qh + i1);
                sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
                for (int j = lane; j < r2; j += 8) {
                    float a = (float)p * ifreq[j];
                    float cs = cos(a), sn = sin(a);
                    float y0 = qh[j], y1 = qh[j + r2];
                    qh[j]      = fma(y0, cs, -y1 * sn);
                    qh[j + r2] = fma(y0, sn,  y1 * cs);
                }
            }
        }
        const int slot64 = win > 0 ? (p % cap_a) : p;
        for (int kvh = sg_id; kvh < KV; kvh += 8) {
            __global const float *kh = k + (size_t)tok * ld_k + (size_t)kvh * D;
            __global const float *vh = v + (size_t)tok * ld_v + (size_t)kvh * D;
            int i0 = lane * 4, i1 = i0 + 32;
            float4 k0 = vload4(0, kh + i0);
            float4 k1 = vload4(0, kh + i1);
            if (k_norm) {
                float4 s2 = fma(k0, k0, k1 * k1);
                float sum = s2.s0 + s2.s1 + s2.s2 + s2.s3;
                float inv_rms = 1.0f / sqrt(sub_group_reduce_add(sum) * inv_d + eps);
                k0 = (k0 * inv_rms) * vload4(0, k_norm + i0);
                k1 = (k1 * inv_rms) * vload4(0, k_norm + i1);
            }
            float inv_v_rms = 1.0f;
            float4 v0 = vload4(0, vh + i0);
            float4 v1 = vload4(0, vh + i1);
            if (v_norm) {
                float4 s2 = fma(v0, v0, v1 * v1);
                float vsum = s2.s0 + s2.s1 + s2.s2 + s2.s3;
                inv_v_rms = 1.0f / sqrt(sub_group_reduce_add(vsum) * inv_d + eps);
            }
            const size_t off = ((size_t)slot64 * KV + kvh) * D;
            vstore4(convert_half4(v0 * inv_v_rms), 0, vc + off + i0);
            vstore4(convert_half4(v1 * inv_v_rms), 0, vc + off + i1);
            if (rd == D) {
                float4 a  = (float)p * vload4(0, ifreq + i0);
                float4 cs = cos(a);
                float4 sn = sin(a);
                vstore4(convert_half4(fma(k0, cs, -k1 * sn)), 0, kc + off + i0);
                vstore4(convert_half4(fma(k0, sn,  k1 * cs)), 0, kc + off + i1);
            } else {
                vstore4(convert_half4(k0), 0, kc + off + i0);
                vstore4(convert_half4(k1), 0, kc + off + i1);
                sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
                for (int j = lane; j < r2; j += 8) {
                    float a = (float)p * ifreq[j];
                    float cs = cos(a), sn = sin(a);
                    float y0 = (float)kc[off + j], y1 = (float)kc[off + j + r2];
                    kc[off + j]      = (half)fma(y0, cs, -y1 * sn);
                    kc[off + j + r2] = (half)fma(y0, sn,  y1 * cs);
                }
            }
        }
        return;
    }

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
            inv_rms = 1.0f / sqrt(sub_group_reduce_add(sum) * inv_d + eps);
        }
        if (rd == D) {
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                int i1 = i0 + h2;
                float8 a  = (float)p * vload8(0, ifreq + i0);
                float8 cs = cos(a);
                float8 sn = sin(a);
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
                    float8 cs = cos(a);
                    float8 sn = sin(a);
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
            inv_rms = 1.0f / sqrt(sub_group_reduce_add(sum) * inv_d + eps);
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
            inv_v_rms = 1.0f / sqrt(sub_group_reduce_add(vsum) * inv_d + eps);
        }
        const size_t off = ((size_t)slot * KV + kvh) * D;
        if (rd == D) {
            for (int c = 0; c < nc; c++) {
                int i0 = c * 64 + lane * 8;
                int i1 = i0 + h2;
                float8 a  = (float)p * vload8(0, ifreq + i0);
                float8 cs = cos(a);
                float8 sn = sin(a);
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
                    float8 cs = cos(a);
                    float8 sn = sin(a);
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

__kernel void gdn_prep_beta_alpha_proj(
    __global const float * restrict ba,
    __global const float * restrict ssm_dt,
    __global const float * restrict ssm_a,
    __global float * restrict decay_out,
    __global float * restrict beta_out,
    int n_tok, int H_v)
{
    const int idx = (int)get_global_id(0);
    if (idx >= n_tok * H_v) return;
    const int t  = idx / H_v;
    const int hv = idx - t * H_v;
    __global const float *row = ba + (size_t)t * (2 * H_v);
    beta_out[(size_t)t * H_v + hv] = native_recip(1.0f + native_exp(-row[hv]));
    float ab = row[H_v + hv] + ssm_dt[hv];
    float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
    decay_out[(size_t)t * H_v + hv] = native_exp(sp * ssm_a[hv]);
}

/* Compute GDN decay and beta directly from Q8-quantized RMSNorm output qa_bytes.
 * Tile: 8 tokens x 16 heads per WG (2 heads per subgroup) with double-buffered SLM float cache
 * and in-register subgroup reductions (zero final barriers).
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: ((n_tok + 7) / 8, (H_v + 15) / 16, 1). */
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
    __local half xs[2][8][256];
    const int tb = (int)get_group_id(0) * 8;
    const int hb = (int)get_group_id(1) * 16;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    if (tb >= n_tok || hb >= H_v) return;

    const int nbt = n_tok - tb < 8 ? n_tok - tb : 8;
    const int nb  = E >> 5;
    const int hv0 = hb + sg;
    const int hv1 = hv0 + 8;
    const int v0  = (hv0 < H_v);
    const int v1  = (hv1 < H_v);

    float acc_a0[8], acc_b0[8], acc_a1[8], acc_b1[8];
    for (int k = 0; k < 8; k++) {
        acc_a0[k] = 0.0f; acc_b0[k] = 0.0f;
        acc_a1[k] = 0.0f; acc_b1[k] = 0.0f;
    }

    /* Prologue: load first 8 Q8 blocks (256 elems) into xs[0] */
    {
        const int bk0 = nb < 8 ? nb : 8;
        if (sg < bk0) {
            for (int k = 0; k < nbt; k++) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + k) * qstride_bytes + (size_t)sg * 40;
                float da = *(__global const float *)ab;
                ushort2 pq = vload2(0, (__global const ushort *)(ab + 6 + lane * 4));
                float4 fv4 = convert_float4(as_char4(pq)) * da;
                vstore4(convert_half4(fv4), 0, &xs[0][k][sg * 32 + lane * 4]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int bi = 0;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bk = nb - b0 < 8 ? nb - b0 : 8;
        const int next_b0 = b0 + 8;
        const int next_bi = bi ^ 1;
        if (next_b0 < nb) {
            const int nbk = nb - next_b0 < 8 ? nb - next_b0 : 8;
            if (sg < nbk) {
                for (int k = 0; k < nbt; k++) {
                    __global const uchar *ab = qa_bytes + (size_t)(tb + k) * qstride_bytes + (size_t)(next_b0 + sg) * 40;
                    float da = *(__global const float *)ab;
                    ushort2 pq = vload2(0, (__global const ushort *)(ab + 6 + lane * 4));
                    float4 fv4 = convert_float4(as_char4(pq)) * da;
                    vstore4(convert_half4(fv4), 0, &xs[next_bi][k][sg * 32 + lane * 4]);
                }
            }
        }

        for (int blk = 0; blk < bk; blk++) {
            const int elem = (b0 + blk) * 32 + lane * 4;
            float4 aw0 = v0 ? vload4(0, alpha_w + (size_t)hv0 * E + elem) : (float4)0.0f;
            float4 bw0 = v0 ? vload4(0, beta_w  + (size_t)hv0 * E + elem) : (float4)0.0f;
            float4 aw1 = v1 ? vload4(0, alpha_w + (size_t)hv1 * E + elem) : (float4)0.0f;
            float4 bw1 = v1 ? vload4(0, beta_w  + (size_t)hv1 * E + elem) : (float4)0.0f;
            for (int k = 0; k < nbt; k++) {
                float4 xv = convert_float4(vload4(0, &xs[bi][k][blk * 32 + lane * 4]));
                acc_a0[k] += dot(aw0, xv);
                acc_b0[k] += dot(bw0, xv);
                acc_a1[k] += dot(aw1, xv);
                acc_b1[k] += dot(bw1, xv);
            }
        }

        if (next_b0 < nb) barrier(CLK_LOCAL_MEM_FENCE);
        bi = next_bi;
    }

    if (v0) {
        const float dt0 = ssm_dt[hv0];
        const float sa0 = ssm_a[hv0];
        for (int k = 0; k < nbt; k++) {
            float ta = sub_group_reduce_add(acc_a0[k]);
            float tb_s = sub_group_reduce_add(acc_b0[k]);
            if (lane == 0) {
                float ab = ta + dt0;
                float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
                decay_out[(size_t)(tb + k) * H_v + hv0] = native_exp(sp * sa0);
                beta_out [(size_t)(tb + k) * H_v + hv0] = native_recip(1.0f + native_exp(-tb_s));
            }
        }
    }
    if (v1) {
        const float dt1 = ssm_dt[hv1];
        const float sa1 = ssm_a[hv1];
        for (int k = 0; k < nbt; k++) {
            float ta = sub_group_reduce_add(acc_a1[k]);
            float tb_s = sub_group_reduce_add(acc_b1[k]);
            if (lane == 0) {
                float ab = ta + dt1;
                float sp = ab > 20.0f ? ab : log1p(native_exp(ab));
                decay_out[(size_t)(tb + k) * H_v + hv1] = native_exp(sp * sa1);
                beta_out [(size_t)(tb + k) * H_v + hv1] = native_recip(1.0f + native_exp(-tb_s));
            }
        }
    }
}

/* Depthwise causal conv1d + SiLU on qkv_raw [n_tok, C] in-place, updating conv_state [(K-1)*C].
 * Group: (64, 1, 1). Grid: ((C + 63)/64, 1, 1). */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gdn_conv_silu(
    __global float * restrict qkv, int ld_qkv,
    __global float * restrict conv_state,
    __global const float * restrict conv_wt,
    int n_tok, int C, int K)
{
    const int ch = (int)get_global_id(0);
    if (ch >= C) return;

    if (K == 4) {
        const float w0 = conv_wt[ch];
        const float w1 = conv_wt[(size_t)C + ch];
        const float w2 = conv_wt[(size_t)2 * C + ch];
        const float w3 = conv_wt[(size_t)3 * C + ch];
        float h0 = conv_state[ch];
        float h1 = conv_state[(size_t)C + ch];
        float h2 = conv_state[(size_t)2 * C + ch];
        __global float *qp = qkv + ch;
        int t = 0;
        for (; t + 3 < n_tok; t += 4) {
            float c0 = qp[(size_t)t * ld_qkv];
            float c1 = qp[(size_t)(t + 1) * ld_qkv];
            float c2 = qp[(size_t)(t + 2) * ld_qkv];
            float c3 = qp[(size_t)(t + 3) * ld_qkv];
            float a0 = fma(h0, w0, fma(h1, w1, fma(h2, w2, c0 * w3)));
            float a1 = fma(h1, w0, fma(h2, w1, fma(c0, w2, c1 * w3)));
            float a2 = fma(h2, w0, fma(c0, w1, fma(c1, w2, c2 * w3)));
            float a3 = fma(c0, w0, fma(c1, w1, fma(c2, w2, c3 * w3)));
            qp[(size_t)t * ld_qkv]       = a0 * native_recip(1.0f + native_exp(-a0));
            qp[(size_t)(t + 1) * ld_qkv] = a1 * native_recip(1.0f + native_exp(-a1));
            qp[(size_t)(t + 2) * ld_qkv] = a2 * native_recip(1.0f + native_exp(-a2));
            qp[(size_t)(t + 3) * ld_qkv] = a3 * native_recip(1.0f + native_exp(-a3));
            h0 = c1; h1 = c2; h2 = c3;
        }
        for (; t < n_tok; t++) {
            float cur = qp[(size_t)t * ld_qkv];
            float acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, cur * w3)));
            qp[(size_t)t * ld_qkv] = acc * native_recip(1.0f + native_exp(-acc));
            h0 = h1; h1 = h2; h2 = cur;
        }
        conv_state[ch]               = h0;
        conv_state[(size_t)C + ch]   = h1;
        conv_state[(size_t)2 * C + ch] = h2;
        return;
    }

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

    if (S == 128) {
        float8 v0 = vload8(0, vec + lane * 8);
        float8 v1 = vload8(0, vec + 64 + lane * 8);
        float8 s8 = v0 * v0 + v1 * v1;
        float sum = s8.s0 + s8.s1 + s8.s2 + s8.s3 + s8.s4 + s8.s5 + s8.s6 + s8.s7;
        float inv = rsqrt(sub_group_reduce_add(sum) + eps) * (is_q ? q_scale : 1.0f);
        vstore8(v0 * inv, 0, vec + lane * 8);
        vstore8(v1 * inv, 0, vec + 64 + lane * 8);
        return;
    }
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
 * Writes FP16 to ha (if non-NULL), FP32 to out_f32 (if non-NULL), and/or Q8_0 to qa_bytes (if non-NULL).
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: ((n_tok * H_v + 7)/8, 1, 1). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_norm_gate(
    __global const float * restrict o, int ld_o,
    __global const float * restrict z, int ld_z,
    __global const float * restrict nw,
    __global half * restrict ha, int ld_ha,
    __global float * restrict out_f32, int ld_f32,
    __global uchar * restrict qa_bytes, int qstride_bytes,
    int n_tok, int H_v, int S, float eps, int use_sigmoid)
{
    const int idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    if (idx >= n_tok * H_v) return;
    const int lane = get_sub_group_local_id();
    const int t  = idx / H_v;
    const int hv = idx - t * H_v;
    __global const float *op = o + (size_t)t * ld_o + (size_t)hv * S;
    __global const float *zp = z + (size_t)t * ld_z + (size_t)hv * S;
    __global half  *hp = ha       ? (ha       + (size_t)t * ld_ha  + (size_t)hv * S) : 0;
    __global float *fp = out_f32  ? (out_f32  + (size_t)t * ld_f32 + (size_t)hv * S) : 0;
    __global uchar *qp = qa_bytes ? (qa_bytes + (size_t)t * qstride_bytes + (size_t)((hv * S) >> 5) * 40) : 0;

    if (S == 128) {
        float4 o0 = vload4(0, op + 0  + lane * 4);
        float4 o1 = vload4(0, op + 32 + lane * 4);
        float4 o2 = vload4(0, op + 64 + lane * 4);
        float4 o3 = vload4(0, op + 96 + lane * 4);
        float sum = dot(o0, o0) + dot(o1, o1) + dot(o2, o2) + dot(o3, o3);
        float inv = rsqrt(sub_group_reduce_add(sum) / 128.0f + eps);
#define GDN_NG_EMIT4(b_idx, ov) do { \
    const int off = ((b_idx) << 5) + lane * 4; \
    float4 zv = vload4(0, zp + off); \
    float4 g = native_recip(1.0f + native_exp(-zv)); \
    if (!use_sigmoid) g *= zv; \
    float4 res = ((ov) * inv) * vload4(0, nw + off) * g; \
    if (qp) store_q8_block4(res, lane, qp + (size_t)(b_idx) * 40); \
    if (hp) vstore4(convert_half4(res), 0, hp + off); \
    if (fp) vstore4(res, 0, fp + off); \
} while (0)
        GDN_NG_EMIT4(0, o0);
        GDN_NG_EMIT4(1, o1);
        GDN_NG_EMIT4(2, o2);
        GDN_NG_EMIT4(3, o3);
#undef GDN_NG_EMIT4
        return;
    }

    float sum = 0.0f;
    for (int i = lane * 8; i < S; i += 64) {
        float8 v = vload8(0, op + i);
        v *= v;
        sum += v.s0 + v.s1 + v.s2 + v.s3 + v.s4 + v.s5 + v.s6 + v.s7;
    }
    float inv = rsqrt(sub_group_reduce_add(sum) / (float)S + eps);

    if (qp) {
        const int nb = S >> 5;
        for (int b = 0; b < nb; b++) {
            const int off = (b << 5) + lane * 4;
            float4 ov = (vload4(0, op + off) * inv) * vload4(0, nw + off);
            float4 zv = vload4(0, zp + off);
            float4 g = native_recip(1.0f + native_exp(-zv));
            if (!use_sigmoid) g *= zv;
            float4 res = ov * g;
            store_q8_block4(res, lane, qp + (size_t)b * 40);
            if (hp) vstore4(convert_half4(res), 0, hp + off);
            if (fp) vstore4(res, 0, fp + off);
        }
    } else {
        for (int i = lane * 8; i < S; i += 64) {
            float8 ov = (vload8(0, op + i) * inv) * vload8(0, nw + i);
            float8 zv = vload8(0, zp + i);
            float8 g = native_recip(1.0f + native_exp(-zv));
            if (!use_sigmoid) g *= zv;
            float8 res = ov * g;
            if (hp) vstore8(convert_half8(res), 0, hp + i);
            if (fp) vstore8(res, 0, fp + i);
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
    __local float v_slm[8][16];
    __local float o_slm[8][16];

    const int gid    = (int)get_group_id(0);
    const int sg_id  = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int lid    = sg_id * 8 + lane;

    if (S == 128) {
        const int hv    = gid >> 3;
        if (hv >= H_v) return;
        const int r_blk = gid & 7;
        const int hk    = hv % H_k;
        const int r0    = r_blk * 16 + sg_id;
        const int r1    = r0 + 8;

        __global float *st_row0 = state + ((size_t)hv * 128 + r0) * 128;
        __global float *st_row1 = state + ((size_t)hv * 128 + r1) * 128;
        float8 s0a = as_float8(intel_sub_group_block_read8((const __global uint *)st_row0));
        float8 s1a = as_float8(intel_sub_group_block_read8((const __global uint *)(st_row0 + 64)));
        float8 s0b = as_float8(intel_sub_group_block_read8((const __global uint *)st_row1));
        float8 s1b = as_float8(intel_sub_group_block_read8((const __global uint *)(st_row1 + 64)));

        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int bk = n_tok - t0 < 8 ? n_tok - t0 : 8;
            if (sg_id < bk) {
                int t = t0 + sg_id;
                const __global uint *qp = (const __global uint *)(q_in + (size_t)t * ld_q + (size_t)hk * 128);
                const __global uint *kp = (const __global uint *)(k_in + (size_t)t * ld_k + (size_t)hk * 128);
                intel_sub_group_block_write8((__local uint *)&q_slm[sg_id][0],  intel_sub_group_block_read8(qp));
                intel_sub_group_block_write8((__local uint *)&q_slm[sg_id][64], intel_sub_group_block_read8(qp + 64));
                intel_sub_group_block_write8((__local uint *)&k_slm[sg_id][0],  intel_sub_group_block_read8(kp));
                intel_sub_group_block_write8((__local uint *)&k_slm[sg_id][64], intel_sub_group_block_read8(kp + 64));
                const __global float *vp = v_in + (size_t)t * ld_v + (size_t)hv * 128 + (size_t)r_blk * 16;
                v_slm[sg_id][lane]     = vp[lane];
                v_slm[sg_id][lane + 8] = vp[lane + 8];
                if (lane == 0) {
                    d_slm[sg_id] = decay[(size_t)t * H_v + hv];
                    b_slm[sg_id] = beta[(size_t)t * H_v + hv];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#define GDN_V2_STEP(ti) do { \
    float8 kv0 = as_float8(intel_sub_group_block_read8((const __local uint *)&k_slm[(ti)][0])); \
    float8 kv1 = as_float8(intel_sub_group_block_read8((const __local uint *)&k_slm[(ti)][64])); \
    float8 mka8 = fma(s0a, kv0, s1a * kv1); \
    float8 mkb8 = fma(s0b, kv0, s1b * kv1); \
    float mka = sub_group_reduce_add(mka8.s0 + mka8.s1 + mka8.s2 + mka8.s3 + mka8.s4 + mka8.s5 + mka8.s6 + mka8.s7); \
    float mkb = sub_group_reduce_add(mkb8.s0 + mkb8.s1 + mkb8.s2 + mkb8.s3 + mkb8.s4 + mkb8.s5 + mkb8.s6 + mkb8.s7); \
    float dec = d_slm[(ti)]; \
    float bet = b_slm[(ti)]; \
    float dja = (v_slm[(ti)][sg_id]     - dec * mka) * bet; \
    float djb = (v_slm[(ti)][sg_id + 8] - dec * mkb) * bet; \
    s0a = fma(dec, s0a, dja * kv0); \
    s1a = fma(dec, s1a, dja * kv1); \
    s0b = fma(dec, s0b, djb * kv0); \
    s1b = fma(dec, s1b, djb * kv1); \
    float8 qv0 = as_float8(intel_sub_group_block_read8((const __local uint *)&q_slm[(ti)][0])); \
    float8 qv1 = as_float8(intel_sub_group_block_read8((const __local uint *)&q_slm[(ti)][64])); \
    float8 oqa8 = fma(s0a, qv0, s1a * qv1); \
    float8 oqb8 = fma(s0b, qv0, s1b * qv1); \
    float oqa = sub_group_reduce_add(oqa8.s0 + oqa8.s1 + oqa8.s2 + oqa8.s3 + oqa8.s4 + oqa8.s5 + oqa8.s6 + oqa8.s7); \
    float oqb = sub_group_reduce_add(oqb8.s0 + oqb8.s1 + oqb8.s2 + oqb8.s3 + oqb8.s4 + oqb8.s5 + oqb8.s6 + oqb8.s7); \
    if (lane == 0) { \
        o_slm[(ti)][sg_id]     = oqa; \
        o_slm[(ti)][sg_id + 8] = oqb; \
    } \
} while (0)
            if (bk == 8) {
                for (int ti = 0; ti < 8; ti++) GDN_V2_STEP(ti);
            } else {
                for (int ti = 0; ti < bk; ti++) GDN_V2_STEP(ti);
            }
#undef GDN_V2_STEP
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg_id < bk) {
                int t = t0 + sg_id;
                __global float *op = out + (size_t)t * ld_out + (size_t)hv * 128 + (size_t)r_blk * 16;
                op[lane]     = o_slm[sg_id][lane];
                op[lane + 8] = o_slm[sg_id][lane + 8];
            }
            if (t0 + 8 < n_tok) barrier(CLK_LOCAL_MEM_FENCE);
        }
        intel_sub_group_block_write8((__global uint *)st_row0,        as_uint8(s0a));
        intel_sub_group_block_write8((__global uint *)(st_row0 + 64), as_uint8(s1a));
        intel_sub_group_block_write8((__global uint *)st_row1,        as_uint8(s0b));
        intel_sub_group_block_write8((__global uint *)(st_row1 + 64), as_uint8(s1b));
        return;
    }

    const int rb_per_hv = (S + 7) >> 3;
    const int hv     = gid / rb_per_hv;
    if (hv >= H_v) return;
    const int r_blk  = gid - hv * rb_per_hv;
    const int hk     = hv % H_k;
    const int r      = r_blk * 8 + sg_id;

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

static inline int8 unpack_s8x16_to_f16_b(uint4 u) {
    half4 h0 = convert_half4(as_char4(u.s0));
    half4 h1 = convert_half4(as_char4(u.s1));
    half4 h2 = convert_half4(as_char4(u.s2));
    half4 h3 = convert_half4(as_char4(u.s3));
    return (int8)(as_int2(h0), as_int2(h1), as_int2(h2), as_int2(h3));
}

static inline int8 unpack_u8x16_to_f16_b(uint4 u) {
    half4 h0 = convert_half4(as_uchar4(u.s0));
    half4 h1 = convert_half4(as_uchar4(u.s1));
    half4 h2 = convert_half4(as_uchar4(u.s2));
    half4 h3 = convert_half4(as_uchar4(u.s3));
    return (int8)(as_int2(h0), as_int2(h1), as_int2(h2), as_int2(h3));
}

static inline float sum_f16x32_pair(uint8 lo_u, uint8 hi_u) {
    half16 hlo = as_half16(lo_u);
    half16 hhi = as_half16(hi_u);
    float8 s8 = convert_float8(hlo.lo) + convert_float8(hlo.hi) +
                convert_float8(hhi.lo) + convert_float8(hhi.hi);
    return (s8.s0 + s8.s1 + s8.s2 + s8.s3) + (s8.s4 + s8.s5 + s8.s6 + s8.s7);
}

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

static inline int dot_s8x16(uint4 w, uint4 a) {
    return dot_4x8packed_ss_int(w.s0, a.s0) + dot_4x8packed_ss_int(w.s1, a.s1)
         + dot_4x8packed_ss_int(w.s2, a.s2) + dot_4x8packed_ss_int(w.s3, a.s3);
}

/* Reuse the CPU's eight-row layout and Q8 activations. Each lane owns a
 * complete output row and accumulates its low and high halves in CPU order. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q6_k_q8(__global const uint *wqs, __global const ushort *wd,
                           __global const char *qa, __global float *y, int nb, int rows) {
    const size_t group = get_group_id(0) * 8 + get_sub_group_id();
    const size_t row = group * 8 + get_sub_group_local_id();
    if (group * 8 >= (size_t)rows) return;
    const int nb_k = nb / 8;
    wqs += group * nb * 64;
    wd += group * nb_k * 72;
    float sum = 0.0f;
    for (int kb = 0; kb < nb_k; kb++) {
        const float d = (float)as_half(intel_sub_group_block_read_us(wd + kb * 72));
        for (int sb = 0; sb < 8; sb++) {
            const int b = kb * 8 + sb;
            __global const char *ab = qa + (size_t)b * 40;
            const float da = *(__global const float *)ab;
            const uint4 lo = intel_sub_group_block_read4(wqs + (size_t)b * 64);
            const uint4 hi = intel_sub_group_block_read4(wqs + (size_t)b * 64 + 32);
            const ushort scales = intel_sub_group_block_read_us(wd + kb * 72 + 8 + sb * 8);
            const uint8 a = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
            const int low = dot_s8x16(lo, a.lo);
            const int high = dot_s8x16(hi, a.hi);
            const float weight_lo = d * (float)(char)(scales & 255u);
            const float weight_hi = d * (float)(char)(scales >> 8);
            sum = fma((float)low, weight_lo * da, sum);
            sum = fma((float)high, weight_hi * da, sum);
        }
    }
    if (row < (size_t)rows) y[row] = sum;
}

/* Compact Q6_K keeps GGUF bits, transposed in eight-row groups for block reads. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q6_k_compact(__global const uint *wqs, __global const ushort *wd,
                                __global const char *qa, __global float *y, int nb, int rows) {
    const size_t group = get_group_id(0) * 8 + get_sub_group_id();
    const size_t row = group * 8 + get_sub_group_local_id();
    if (group * 8 >= (size_t)rows) return;
    const int nb_k = nb / 8;
    wqs += group * nb_k * 384;
    wd += group * nb_k * 72;
    float sum = 0.0f;
    for (int kb = 0; kb < nb_k; kb++) {
        const float d = (float)as_half(intel_sub_group_block_read_us(wd + kb * 72));
        for (int sb = 0; sb < 8; sb++) {
            const int half_block = sb / 4;
            const int part = sb % 4;
            __global const uint *bits = wqs + kb * 384;
            const uint8 ql = intel_sub_group_block_read8(bits + (half_block * 16 + (part & 1) * 8) * 8);
            const uint8 qh = intel_sub_group_block_read8(bits + (32 + half_block * 8) * 8);
            const uint8 signed_q = (((ql >> (part / 2 * 4)) & 0x0f0f0f0fu) |
                                    (((qh >> (part * 2)) & 0x03030303u) << 4)) ^ 0x20202020u;
            const uint8 weights = signed_q | (((signed_q & 0x20202020u) << 1) | ((signed_q & 0x20202020u) << 2));
            __global const char *ab = qa + (size_t)(kb * 8 + sb) * 40;
            const float da = *(__global const float *)ab;
            const uint8 a = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
            const ushort scales = intel_sub_group_block_read_us(wd + kb * 72 + 8 + sb * 8);
            sum = fma((float)dot_s8x16(weights.lo, a.lo), (d * (float)(char)(scales & 255u)) * da, sum);
            sum = fma((float)dot_s8x16(weights.hi, a.hi), (d * (float)(char)(scales >> 8)) * da, sum);
        }
    }
    if (row < (size_t)rows) y[row] = sum;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_q6_k_two_rows(__global const uint *wqs, __global const ushort *wd,
                                 __global const char *qa, __global float *y, int nb, int rows) {
    const size_t group = (get_group_id(0) * 8 + get_sub_group_id()) * 2;
    const size_t row = group * 8 + get_sub_group_local_id();
    if (group * 8 >= (size_t)rows) return;
    const int nb_k = nb / 8;
    float sum[2] = { 0.0f, 0.0f };
    for (int kb = 0; kb < nb_k; kb++) {
        float d[2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const size_t g = (group + i) * 8 < (size_t)rows ? group + i : group;
            d[i] = (float)as_half(intel_sub_group_block_read_us(wd + (g * nb_k + kb) * 72));
        }
        for (int sb = 0; sb < 8; sb++) {
            const int b = kb * 8 + sb;
            __global const char *ab = qa + (size_t)b * 40;
            const float da = *(__global const float *)ab;
            const uint8 a = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const size_t g = (group + i) * 8 < (size_t)rows ? group + i : group;
                __global const uint *bits = wqs + (g * nb + b) * 64;
                const uint4 lo = intel_sub_group_block_read4(bits);
                const uint4 hi = intel_sub_group_block_read4(bits + 32);
                const ushort scales = intel_sub_group_block_read_us(wd + (g * nb_k + kb) * 72 + 8 + sb * 8);
                sum[i] = fma((float)dot_s8x16(lo, a.lo), (d[i] * (float)(char)(scales & 255u)) * da, sum[i]);
                sum[i] = fma((float)dot_s8x16(hi, a.hi), (d[i] * (float)(char)(scales >> 8)) * da, sum[i]);
            }
        }
    }
    if (row < (size_t)rows) y[row] = sum[0];
    if (row + 8 < (size_t)rows) y[row + 8] = sum[1];
}

/* Q6_K (8-row repacked int8 wqs + 72 u16 wd per 256-blk) x FP16 XMX kernel: 256 rows x 64 tokens per WG. */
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

static inline int8 unpack_bf16x16_to_f16_b(__global const ushort *wr) {
    ushort8 u0 = vload8(0, wr);
    ushort8 u1 = vload8(0, wr + 8);
    half8 h0 = convert_half8(as_float8(convert_uint8(u0) << 16));
    half8 h1 = convert_half8(as_float8(convert_uint8(u1) << 16));
    return (int8)(as_int4(h0), as_int4(h1));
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

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void rmsnorm_to_f32(
    __global const float *x, int ldx,
    __global const float *w,
    __global float *dst, int ld_dst,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    __global const float *xt = x + (size_t)tok * ldx;
    __global float *dt       = dst + (size_t)tok * ld_dst;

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
        float total = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = 1.0f / sqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_rms = slm_sum[0];
    for (int i = lid * 8; i < E; i += 512) {
        float8 v = vload8(0, xt + i);
        float8 wv = vload8(0, w + i);
        vstore8((v * inv_rms) * wv, 0, dt + i);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void fused_add_rmsnorm_f32(
    __global float *x, int ldx,
    __global const float *res, int ld_res,
    __global const float *post_w,
    __global const float *next_w,
    __global float *dst, int ld_dst,
    int n_tok, int E, float eps, float out_scale)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    __global float *xt       = x   + (size_t)tok * ldx;
    __global const float *rt = res + (size_t)tok * ld_res;
    __global float *dt       = dst + (size_t)tok * ld_dst;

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
            float total = sub_group_reduce_add(slm_sum[lane]);
            if (lane == 0) slm_sum[0] = 1.0f / sqrt(total / (float)E + eps);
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
        float total = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = 1.0f / sqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_rms_x = slm_sum[0];
    for (int i = lid * 8; i < E; i += 512) {
        float8 new_v = vload8(0, xt + i);
        float8 nw = vload8(0, next_w + i);
        vstore8((new_v * inv_rms_x) * nw, 0, dt + i);
    }
}

__kernel void silu_mul_to_f32(
    __global const float *gate, int ld_gate,
    __global const float *up,   int ld_up,
    __global float *dst,        int ld_dst,
    int n_tok, int FF, int act_type)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    const int lid = (int)get_local_id(0);
    __global const float *gt = gate + (size_t)tok * ld_gate;
    __global const float *ut = up   + (size_t)tok * ld_up;
    __global float *dt       = dst  + (size_t)tok * ld_dst;
    for (int i = lid * 8; i < FF; i += 512) {
        vstore8(act_mul8(vload8(0, gt + i), vload8(0, ut + i), act_type), 0, dt + i);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gdn_prep_alpha_beta_f32(
    __global const float * restrict fa, int ld_fa,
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

    __global const float *xt = fa + (size_t)t * ld_fa;
    __global const float *aw = alpha_w + (size_t)hv * E;
    __global const float *bw = beta_w  + (size_t)hv * E;
    float acc_a = 0.0f, acc_b = 0.0f;
    for (int i = lid * 8; i < E; i += 512) {
        float8 xv = vload8(0, xt + i);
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
            float sp = ab > 20.0f ? ab : log1p(exp(ab));
            decay_out[(size_t)t * H_v + hv] = exp(sp * ssm_a[hv]);
            beta_out [(size_t)t * H_v + hv] = 1.0f / (1.0f + exp(-tb));
        }
    }
}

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

static inline int8 unpack_iq4nl_lo_to_f16_b(uint4 pk, __local const half *lut) {
    half4 h0 = (half4)(lut[ pk.s0        & 15u], lut[(pk.s0 >>  8) & 15u],
                       lut[(pk.s0 >> 16) & 15u], lut[(pk.s0 >> 24) & 15u]);
    half4 h1 = (half4)(lut[ pk.s1        & 15u], lut[(pk.s1 >>  8) & 15u],
                       lut[(pk.s1 >> 16) & 15u], lut[(pk.s1 >> 24) & 15u]);
    half4 h2 = (half4)(lut[ pk.s2        & 15u], lut[(pk.s2 >>  8) & 15u],
                       lut[(pk.s2 >> 16) & 15u], lut[(pk.s2 >> 24) & 15u]);
    half4 h3 = (half4)(lut[ pk.s3        & 15u], lut[(pk.s3 >>  8) & 15u],
                       lut[(pk.s3 >> 16) & 15u], lut[(pk.s3 >> 24) & 15u]);
    return (int8)(as_int2(h0), as_int2(h1), as_int2(h2), as_int2(h3));
}

static inline int8 unpack_iq4nl_hi_to_f16_b(uint4 pk, __local const half *lut) {
    half4 h0 = (half4)(lut[(pk.s0 >>  4) & 15u], lut[(pk.s0 >> 12) & 15u],
                       lut[(pk.s0 >> 20) & 15u], lut[(pk.s0 >> 28) & 15u]);
    half4 h1 = (half4)(lut[(pk.s1 >>  4) & 15u], lut[(pk.s1 >> 12) & 15u],
                       lut[(pk.s1 >> 20) & 15u], lut[(pk.s1 >> 28) & 15u]);
    half4 h2 = (half4)(lut[(pk.s2 >>  4) & 15u], lut[(pk.s2 >> 12) & 15u],
                       lut[(pk.s2 >> 20) & 15u], lut[(pk.s2 >> 28) & 15u]);
    half4 h3 = (half4)(lut[(pk.s3 >>  4) & 15u], lut[(pk.s3 >> 12) & 15u],
                       lut[(pk.s3 >> 20) & 15u], lut[(pk.s3 >> 28) & 15u]);
    return (int8)(as_int2(h0), as_int2(h1), as_int2(h2), as_int2(h3));
}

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

static inline float gpu_ue4m3_to_f32(uint x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint exp = (x >> 3) & 0xFu;
    uint man = x & 0x7u;
    if (exp == 0u) return (float)man * (1.0f / 1024.0f);
    return as_float(((exp + 119u) << 23) | (man << 20));
}

static inline int8 unpack_nvfp4_sub_to_f16_b(uint2 pk, __local const half *lut) {
    half4 h0 = (half4)(lut[ pk.s0        & 15u], lut[(pk.s0 >>  8) & 15u],
                       lut[(pk.s0 >> 16) & 15u], lut[(pk.s0 >> 24) & 15u]);
    half4 h1 = (half4)(lut[ pk.s1        & 15u], lut[(pk.s1 >>  8) & 15u],
                       lut[(pk.s1 >> 16) & 15u], lut[(pk.s1 >> 24) & 15u]);
    half4 h2 = (half4)(lut[(pk.s0 >>  4) & 15u], lut[(pk.s0 >> 12) & 15u],
                       lut[(pk.s0 >> 20) & 15u], lut[(pk.s0 >> 28) & 15u]);
    half4 h3 = (half4)(lut[(pk.s1 >>  4) & 15u], lut[(pk.s1 >> 12) & 15u],
                       lut[(pk.s1 >> 20) & 15u], lut[(pk.s1 >> 28) & 15u]);
    return (int8)(as_int2(h0), as_int2(h1), as_int2(h2), as_int2(h3));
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

__kernel void inkling_copy_f32(__global float * restrict dst, __global const float * restrict src, uint count) {
    uint i = (uint)get_global_id(0);
    if (i < count) dst[i] = src[i];
}

__kernel void inkling_add_f32(__global float * restrict dst, __global const float * restrict a, __global const float * restrict b, uint count) {
    uint i = (uint)get_global_id(0);
    if (i < count) dst[i] = a[i] + b[i];
}

/* Mix n_blocks + 1 states using n_q queries. local_size = 256, groupCountX = n_tok. */
__kernel void inkling_mix_f32(
    __global const float * restrict blocks_base, int n_blocks,
    __global const float * restrict cur,
    __global const float * restrict query, int n_q,
    __global float * restrict out,
    int n_tok, int E)
{
    __local float inv_rms[64];
    __local float w_sm[4][64];

    const int t = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (t >= n_tok) return;

    const int S = n_blocks + 1;
    const float qscale = rsqrt((float)E);

    for (int s = 0; s < S; s++) {
        __global const float *src = (s < n_blocks)
            ? (blocks_base + ((size_t)s * n_tok + t) * E)
            : (cur + (size_t)t * E);
        float ss = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int i = lid; i < E; i += 256) {
            float v = src[i];
            ss = fma(v, v, ss);
            if (n_q > 0) d0 = fma(v, query[i], d0);
            if (n_q > 1) d1 = fma(v, query[E + i], d1);
            if (n_q > 2) d2 = fma(v, query[2 * E + i], d2);
            if (n_q > 3) d3 = fma(v, query[3 * E + i], d3);
        }
        float tot_ss = work_group_reduce_add(ss);
        float ir = rsqrt(tot_ss / (float)E + 1e-6f);
        if (lid == 0) inv_rms[s] = ir;
        if (n_q > 0) { float t0 = work_group_reduce_add(d0); if (lid == 0) w_sm[0][s] = t0 * ir * qscale; }
        if (n_q > 1) { float t1 = work_group_reduce_add(d1); if (lid == 0) w_sm[1][s] = t1 * ir * qscale; }
        if (n_q > 2) { float t2 = work_group_reduce_add(d2); if (lid == 0) w_sm[2][s] = t2 * ir * qscale; }
        if (n_q > 3) { float t3 = work_group_reduce_add(d3); if (lid == 0) w_sm[3][s] = t3 * ir * qscale; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < n_q) {
        float mx = -INFINITY;
        for (int s = 0; s < S; s++) mx = fmax(mx, w_sm[lid][s]);
        float sum = 0.0f;
        for (int s = 0; s < S; s++) {
            float e = exp(w_sm[lid][s] - mx);
            w_sm[lid][s] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;
        for (int s = 0; s < S; s++) w_sm[lid][s] *= inv_sum * inv_rms[s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = lid; i < E; i += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int s = 0; s < S; s++) {
            __global const float *src = (s < n_blocks)
                ? (blocks_base + ((size_t)s * n_tok + t) * E)
                : (cur + (size_t)t * E);
            float v = src[i];
            if (n_q > 0) a0 = fma(w_sm[0][s], v, a0);
            if (n_q > 1) a1 = fma(w_sm[1][s], v, a1);
            if (n_q > 2) a2 = fma(w_sm[2][s], v, a2);
            if (n_q > 3) a3 = fma(w_sm[3][s], v, a3);
        }
        if (n_q > 0) out[((size_t)0 * n_tok + t) * E + i] = a0;
        if (n_q > 1) out[((size_t)1 * n_tok + t) * E + i] = a1;
        if (n_q > 2) out[((size_t)2 * n_tok + t) * E + i] = a2;
        if (n_q > 3) out[((size_t)3 * n_tok + t) * E + i] = a3;
    }
}

/* Normalize cur and msg into gf_tmp[t][0..2E-1]. local_size = 256, groupCountX = n_tok. */
__kernel void inkling_ctrl_norm_f32(
    __global const float * restrict cur,
    __global const float * restrict msg,
    __global float * restrict gf_tmp,
    int n_tok, int E)
{
    const int t = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (t >= n_tok) return;
    __global const float *cp = cur + (size_t)t * E;
    __global const float *mp = msg + (size_t)t * E;
    __global float *gp = gf_tmp + (size_t)t * 2 * E;

    float ssc = 0.0f, ssm = 0.0f;
    for (int i = lid; i < E; i += 256) {
        float vc = cp[i], vm = mp[i];
        ssc = fma(vc, vc, ssc);
        ssm = fma(vm, vm, ssm);
    }
    float irc = rsqrt(work_group_reduce_add(ssc) / (float)E + 1e-6f);
    float irm = rsqrt(work_group_reduce_add(ssm) / (float)E + 1e-6f);
    for (int i = lid; i < E; i += 256) {
        gp[i]     = cp[i] * irc;
        gp[E + i] = mp[i] * irm;
    }
}

/* gate_tmp[t][r] = dot(gf_tmp[t], w_down[r], 2*E). local_size = 256, groupCountX = rank, groupCountY = n_tok. */
__kernel void inkling_ctrl_down_f32(
    __global const float * restrict gf_tmp,
    __global const float * restrict w_down,
    __global float * restrict gate_tmp,
    int n_tok, int E, int rank)
{
    const int r = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (r >= rank || t >= n_tok) return;
    __global const float *gp = gf_tmp + (size_t)t * 2 * E;
    __global const float *wp = w_down + (size_t)r * 2 * E;
    float acc = 0.0f;
    for (int i = lid; i < 2 * E; i += 256)
        acc = fma(gp[i], wp[i], acc);
    float sum = work_group_reduce_add(acc);
    if (lid == 0) gate_tmp[(size_t)t * rank + r] = sum;
}

/* out[t,i] = cur[t,i] - tanh(g*w_fgt)*cur[t,i] + tanh(g*w_gain)*msg[t,i]. local_size = 64, groupCountX = (E+63)/64, groupCountY = n_tok. */
__kernel void inkling_ctrl_apply_f32(
    __global const float * restrict cur,
    __global const float * restrict msg,
    __global const float * restrict gate_tmp,
    __global const float * restrict w_gain,
    __global const float * restrict w_fgt,
    __global float * restrict out,
    int n_tok, int E, int rank)
{
    __local float g_slm[128];
    const int i = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (t >= n_tok) return;
    if (lid < rank) g_slm[lid] = gate_tmp[(size_t)t * rank + lid];
    if (rank > 64 && lid + 64 < rank) g_slm[lid + 64] = gate_tmp[(size_t)t * rank + lid + 64];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (i >= E) return;
    __global const float *wg = w_gain + (size_t)i * rank;
    __global const float *wf = w_fgt  + (size_t)i * rank;
    float dg = 0.0f, df = 0.0f;
    for (int r = 0; r < rank; r++) {
        float gv = g_slm[r];
        dg = fma(gv, wg[r], dg);
        df = fma(gv, wf[r], df);
    }
    float gain = tanh(dg);
    float fgt  = tanh(df);
    size_t idx = (size_t)t * E + i;
    float cv = cur[idx], mv = msg[idx];
    out[idx] = cv - fgt * cv + gain * mv;
}

/* Causal shortconv (conv_k <= 16) + optional dynamic taps + state update. local_size = 64, groupCountX = (C+63)/64. */
__kernel void inkling_conv1d_f32(
    __global float * restrict cur, int C,
    __global const float * restrict weight,
    __global const float * restrict dynamic,
    int n_heads,
    __global float * restrict state, int sconv_stride, int ch_off,
    int n_tok, int K,
    __global float * restrict snaps, ulong snap_stride, ulong snap_layer_off)
{
    const int ch = (int)get_global_id(0);
    if (ch >= C) return;

    const int hd = n_heads > 0 ? C / n_heads : C;
    const float scale = rsqrt((float)((dynamic ? 2 : 1) * K + 1));
    __global float *st_ch = state + ch_off;
    __global const float *w = weight + (size_t)ch * K;
    const int h = dynamic ? (ch / hd) : 0;

    float hist[16];
    for (int k = 0; k < K - 1; k++)
        hist[k] = st_ch[(size_t)k * sconv_stride + ch];

    for (int t = 0; t < n_tok; t++) {
        float x_cur = cur[(size_t)t * C + ch];
        float acc = x_cur;
        for (int k = 0; k < K - 1; k++) acc = fma(w[k], hist[k], acc);
        acc = fma(w[K - 1], x_cur, acc);
        if (dynamic) {
            __global const float *tap = dynamic + ((size_t)t * n_heads + h) * K;
            acc = fma(tap[0], x_cur, acc);
            for (int lag = 1; lag < K; lag++)
                acc = fma(tap[lag], hist[K - 1 - lag], acc);
        }
        cur[(size_t)t * C + ch] = acc * scale;
        for (int k = 0; k < K - 2; k++) hist[k] = hist[k + 1];
        hist[K - 2] = x_cur;
        if (snaps) {
            __global float *st_t = snaps + (ulong)t * snap_stride + snap_layer_off;
            for (int k = 0; k < K - 1; k++)
                st_t[(size_t)k * sconv_stride + ch] = hist[k];
        }
    }
    for (int k = 0; k < K - 1; k++)
        st_ch[(size_t)k * sconv_stride + ch] = hist[k];
}

/* Scale + L2 clip + optional tau. local_size = 32, groupCountX = n_heads, groupCountY = n_tok. */
__kernel void inkling_l2_clip_tau_f32(
    __global float * restrict cur, int dim, int n_heads,
    __global const float * restrict scale,
    float threshold, int apply_tau, int pos0, float alpha, float inv_floor, int n_tok)
{
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (h >= n_heads || t >= n_tok) return;

    float tau = 1.0f;
    if (apply_tau) {
        float ratio = fmax(1.0f, (float)(pos0 + t + 1) * inv_floor);
        tau = 1.0f + alpha * log(ratio);
    }

    __global float *v = cur + ((size_t)t * n_heads + h) * dim;
    __global const float *sc = scale ? (scale + (size_t)h * dim) : 0;
    float ss = 0.0f;
    for (int i = lid; i < dim; i += 32) {
        float val = sc ? (v[i] * sc[i]) : v[i];
        if (sc) v[i] = val;
        ss = fma(val, val, ss);
    }
    float norm = sqrt(work_group_reduce_add(ss)) + 1e-6f;
    float factor = clamp(threshold / norm, 0.0f, 1.0f) * tau;
    for (int i = lid; i < dim; i += 32)
        v[i] *= factor;
}

/* V RMSNorm + store K, V into FP16 KV cache. local_size = 32, groupCountX = KV, groupCountY = n_tok. */
__kernel void inkling_kv_store_f16(
    __global const float * restrict k,
    __global float * restrict v,
    __global half * restrict kc,
    __global half * restrict vc,
    int pos0, int win, int cap_a, float eps, int n_tok, int KV, int D)
{
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (h >= KV || t >= n_tok) return;

    const int kvd = KV * D;
    __global const float *kh = k + (size_t)t * kvd + (size_t)h * D;
    __global float       *vh = v + (size_t)t * kvd + (size_t)h * D;
    float ss = 0.0f;
    for (int d = lid; d < D; d += 32) {
        float val = vh[d];
        ss = fma(val, val, ss);
    }
    float ir = rsqrt(work_group_reduce_add(ss) / (float)D + eps);
    int pos = pos0 + t;
    int slot = win ? (pos % cap_a) : pos;
    __global half *kd = kc + (size_t)slot * kvd + (size_t)h * D;
    __global half *vd = vc + (size_t)slot * kvd + (size_t)h * D;
    for (int d = lid; d < D; d += 32) {
        float vn = vh[d] * ir;
        vh[d] = vn;
        kd[d] = (half)kh[d];
        vd[d] = (half)vn;
    }
}

/* Relative-position bias table: table_tmp[t, h, d] = dot(rel_bias[d], r[t, h], n_rel) - sinks[t, h].
 * local_size = 64, groupCountX = H, groupCountY = n_tok. */
__kernel void inkling_rel_table_f32(
    __global const float * restrict r,
    __global const float * restrict rel_bias,
    __global const float * restrict sinks,
    __global float * restrict table_tmp,
    int pos0, int n_tok, int H, int n_rel, int n_ext)
{
    __local float r_slm[32];
    const int h = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    if (h >= H || t >= n_tok) return;

    const int idx = t * H + h;
    if (lid < n_rel) r_slm[lid] = r[(size_t)idx * n_rel + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int qpos = pos0 + t;
    const int dmax = qpos + 1 < n_ext ? qpos + 1 : n_ext;
    const float sink = sinks[idx];
    __global float *tbl = table_tmp + (size_t)idx * n_ext;

    for (int d = lid; d < dmax; d += 64) {
        __global const float *rb = rel_bias + (size_t)d * n_rel;
        float acc = 0.0f;
        for (int k = 0; k < n_rel; k++) acc = fma(rb[k], r_slm[k], acc);
        tbl[d] = acc - sink;
    }
}

/* Inkling-2 XMX FlashAttention with relative-position bias table + virtual sink (m=0, l=1, acc=0).
 * D=128, FP16 KV cache, local_size = 64 (8 subgroups), 16 tokens per WG. */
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
__kernel void inkling_situ_f16(
    __global const float * restrict gu,
    __global half * restrict dst_f16,
    __global const float * restrict pair_scales,
    int n_pairs, int FF, float beta, float linear_beta)
{
    const int i = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int p = (int)get_group_id(1);
    if (i >= FF || p >= n_pairs) return;
    float sc = pair_scales ? pair_scales[p] : 1.0f;
    float g = gu[(size_t)p * 2 * FF + i] * sc;
    float u = gu[(size_t)p * 2 * FF + FF + i] * sc;
    float act = beta * tanh(g / beta) * (1.0f / (1.0f + exp(-g)));
    if (linear_beta > 0.0f) u = linear_beta * tanh(u / linear_beta);
    dst_f16[(size_t)p * FF + i] = (half)(act * u);
}

/* Scatter-add weighted expert outputs into moe_out[t][E]. local_size = 64, groupCountX = (E+63)/64, groupCountY = n_tok. */
__kernel void inkling_moe_scatter_add_f32(
    __global float * restrict moe_out,
    __global const float * restrict dn_out,
    __global const int * restrict tok_batch_slot,
    __global const float * restrict weights,
    int n_tok, int K, int E, int zero_init)
{
    const int i = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int t = (int)get_group_id(1);
    if (i >= E || t >= n_tok) return;
    float acc = zero_init ? 0.0f : moe_out[(size_t)t * E + i];
    for (int k = 0; k < K; k++) {
        int slot = tok_batch_slot[t * K + k];
        if (slot >= 0) {
            float w = weights[t * K + k];
            acc = fma(w, dn_out[(size_t)slot * E + i], acc);
        }
    }
    moe_out[(size_t)t * E + i] = acc;
}

/* GPU MoE top-K router: F32 dot product -> sigmoid -> + exp_b -> top-K -> normalize * w_scale * dn_scale.
 * local_size = 128 (16 subgroups of 8), groupCountX = n_tok, groupCountY = 1. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void inkling_moe_route_top8(
    __global const float * restrict x_norm,
    __global const float * restrict gate_w,
    __global const float * restrict exp_b,
    __global const float * restrict dn_scale,
    __global int * restrict moe_ids,
    __global float * restrict scaled_weights,
    int E, int n_exp, int K, float w_scale)
{
    __local float slm_probs[256];
    __local uchar slm_used[256];

    const int t = (int)get_group_id(0);
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    slm_used[lid] = 0;
    if (lid + 128 < 256) slm_used[lid + 128] = 0;

    __global const float *xn = x_norm + (size_t)t * E;
    if ((E & 3) == 0) {
        const int E4 = E >> 2;
        __global const float4 *xn4 = (__global const float4 *)xn;
        for (int e_id = sg_id; e_id < n_exp; e_id += 16) {
            __global const float4 *gw4 = (__global const float4 *)(gate_w + (size_t)e_id * E);
            float sum = 0.0f;
            for (int i = lane; i < E4; i += 8) {
                float4 xv = xn4[i], gv = gw4[i];
                sum = fma(xv.x, gv.x, fma(xv.y, gv.y, fma(xv.z, gv.z, fma(xv.w, gv.w, sum))));
            }
            float lg = sub_group_reduce_add(sum);
            if (lane == 0) slm_probs[e_id] = 1.0f / (1.0f + exp(-lg));
        }
    } else {
        for (int e_id = sg_id; e_id < n_exp; e_id += 16) {
            __global const float *gw = gate_w + (size_t)e_id * E;
            float sum = 0.0f;
            for (int i = lane; i < E; i += 8) sum = fma(xn[i], gw[i], sum);
            float lg = sub_group_reduce_add(sum);
            if (lane == 0) slm_probs[e_id] = 1.0f / (1.0f + exp(-lg));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < K; k++) {
            float best_sc = -INFINITY;
            int best_id = 0x7fffffff;
            for (int e_id = lane; e_id < n_exp; e_id += 8) {
                if (!slm_used[e_id]) {
                    float sc = slm_probs[e_id] + (exp_b ? exp_b[e_id] : 0.0f);
                    if (sc > best_sc) { best_sc = sc; best_id = e_id; }
                }
            }
            float gmax = sub_group_reduce_max(best_sc);
            int cand = (best_sc == gmax) ? best_id : 0x7fffffff;
            int winner = sub_group_reduce_min(cand);
            if (lane == 0) {
                slm_used[winner] = 1;
                float p = slm_probs[winner];
                w_sum += p;
                moe_ids[t * K + k] = winner;
                scaled_weights[t * K + k] = p * (dn_scale ? dn_scale[winner] : 1.0f);
            }
        }
        if (lane == 0) {
            float inv = w_scale / (w_sum + 1e-20f);
            for (int k = 0; k < K; k++) scaled_weights[t * K + k] *= inv;
        }
    }
}

/* Build expert bucket offsets, tok_batch_slot, pair_src_tok, pair_scales, and grouped GEMM tile descriptors.
 * local_size = 256, groupCountX = 1, groupCountY = 1. */
__kernel void inkling_moe_bucket_plan(
    __global const int * restrict moe_ids,
    __global const float * restrict gu_scale,
    __global int * restrict tok_batch_slot,
    __global int * restrict pair_src_tok,
    __global float * restrict pair_scales,
    __global int4 * restrict tiles,
    __global int * restrict n_tiles_out,
    int n_pairs, int K, int n_exp, int tile_m)
{
    __local volatile int slm_cnt[256];
    __local int slm_off[256];
    __local volatile int slm_cur[256];
    __local int slm_tcnt[256];
    __local int slm_toff[256];

    const int lid = (int)get_local_id(0);
    slm_cnt[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int pk = lid; pk < n_pairs; pk += 256)
        atomic_inc(&slm_cnt[moe_ids[pk]]);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        int off = 0, toff = 0;
        for (int e = 0; e < n_exp; e++) {
            int c = slm_cnt[e];
            int tc = (c + tile_m - 1) / tile_m;
            slm_off[e] = off;
            slm_cur[e] = off;
            slm_tcnt[e] = tc;
            slm_toff[e] = toff;
            off += c;
            toff += tc;
        }
        n_tiles_out[0] = toff;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int pk = lid; pk < n_pairs; pk += 256) {
        int e = moe_ids[pk];
        int pos = atomic_inc(&slm_cur[e]);
        tok_batch_slot[pk] = pos;
        pair_src_tok[pos] = pk / K;
        pair_scales[pos] = gu_scale ? gu_scale[e] : 1.0f;
    }

    if (lid < n_exp) {
        int c = slm_cnt[lid];
        if (c > 0) {
            int tc = slm_tcnt[lid];
            int toff = slm_toff[lid];
            int eoff = slm_off[lid];
            for (int mt = 0; mt < tc; mt++)
                tiles[toff + mt] = (int4)(lid, eoff, c, mt * tile_m);
        }
    }
}

/* Scatter x_norm[t, E] -> moe_in_f16[pos, E] using pair_src_tok[pos].
 * local_size = 64, groupCountX = (E+63)/64, groupCountY = n_pairs. */
__kernel void inkling_moe_scatter_in_f16(
    __global const float * restrict x_norm,
    __global const int * restrict pair_src_tok,
    __global half * restrict moe_in_f16,
    int E, int n_pairs)
{
    const int i = (int)get_group_id(0) * 64 + (int)get_local_id(0);
    const int p = (int)get_group_id(1);
    if (i >= E || p >= n_pairs) return;
    const int t = pair_src_tok[p];
    moe_in_f16[(size_t)p * E + i] = (half)x_norm[(size_t)t * E + i];
}

__kernel void inkling_moe_scatter_in_f16_h(
    __global const half * restrict x_f16,
    __global const int * restrict pair_src_tok,
    __global half * restrict moe_in_f16,
    int E, int n_pairs)
{
    const int i = ((int)get_group_id(0) * 64 + (int)get_local_id(0)) * 4;
    const int p = (int)get_group_id(1);
    if (i >= E || p >= n_pairs) return;
    const int t = pair_src_tok[p];
    if (i + 4 <= E) {
        vstore4(vload4(0, x_f16 + (size_t)t * E + i), 0, moe_in_f16 + (size_t)p * E + i);
    } else {
        for (int k = i; k < E; k++) moe_in_f16[(size_t)p * E + k] = x_f16[(size_t)t * E + k];
    }
}

/* Indirect grouped NVFP4 x FP16 XMX kernel (tile_m = 8): local_size = 32 (4 subgroups), 64 rows x 8 tokens per WG. */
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
__kernel void hadamard_f16(
    __global const half * restrict src,
    __global half * restrict dst,
    __global const char * restrict sign,
    int ld_src, int ld_dst,
    int block_size, int nk, int rep, int hd)
{
    __local float smem[4096];
    __local float smax[16];
    const int base = (int)get_group_id(0) * block_size;
    const int t    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    __global const half *sp = src + (size_t)t * ld_src;
    for (int i = lid; i < block_size; i += 256) {
        int col = base + i;
        int src_col = col;
        if (rep > 1) {
            int d = col % hd, kr = col / hd;
            int r = kr % rep, k = kr / rep;
            src_col = (r * nk + k) * hd + d;
        }
        float v = (float)sp[src_col];
        if (sign) v *= (float)sign[col];
        smem[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int span = 1; span < block_size; span <<= 1) {
        for (int pair = lid; pair < (block_size >> 1); pair += 256) {
            int k = (pair & ~(span - 1)) << 1;
            int j = pair & (span - 1);
            int idx0 = k + j, idx1 = idx0 + span;
            float a = smem[idx0], b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sc = rsqrt((float)block_size);
    __global half *dp = dst + (size_t)t * ld_dst + base;
    for (int i = lid; i < block_size; i += 256)
        dp[i] = (half)(smem[i] * sc);
}

__kernel void hadamard_f32(
    __global const float * restrict src,
    __global float * restrict dst,
    __global const char * restrict sign,
    int ld_src, int ld_dst,
    int block_size, int nk, int rep, int hd)
{
    __local float smem[4096];
    __local float smax[16];
    const int base = (int)get_group_id(0) * block_size;
    const int t    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    __global const float *sp = src + (size_t)t * ld_src;
    for (int i = lid; i < block_size; i += 256) {
        int col = base + i;
        int src_col = col;
        if (rep > 1) {
            int d = col % hd, kr = col / hd;
            int r = kr % rep, k = kr / rep;
            src_col = (r * nk + k) * hd + d;
        }
        float v = sp[src_col];
        if (sign) v *= (float)sign[col];
        smem[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int span = 1; span < block_size; span <<= 1) {
        for (int pair = lid; pair < (block_size >> 1); pair += 256) {
            int k = (pair & ~(span - 1)) << 1;
            int j = pair & (span - 1);
            int idx0 = k + j, idx1 = idx0 + span;
            float a = smem[idx0], b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sc = rsqrt((float)block_size);
    __global float *dp = dst + (size_t)t * ld_dst + base;
    for (int i = lid; i < block_size; i += 256)
        dp[i] = smem[i] * sc;
}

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
inline void had128_sg16_q8_128(float8 v, int lane, __global uchar * restrict dp) {
    float8 p1 = (float8)(v.s0 + v.s1, v.s0 - v.s1, v.s2 + v.s3, v.s2 - v.s3,
                         v.s4 + v.s5, v.s4 - v.s5, v.s6 + v.s7, v.s6 - v.s7);
    float8 p2 = (float8)(p1.s0 + p1.s2, p1.s1 + p1.s3, p1.s0 - p1.s2, p1.s1 - p1.s3,
                         p1.s4 + p1.s6, p1.s5 + p1.s7, p1.s4 - p1.s6, p1.s5 - p1.s7);
    v = (float8)(p2.s0 + p2.s4, p2.s1 + p2.s5, p2.s2 + p2.s6, p2.s3 + p2.s7,
                 p2.s0 - p2.s4, p2.s1 - p2.s5, p2.s2 - p2.s6, p2.s3 - p2.s7);
    for (int mask = 1; mask <= 8; mask <<= 1) {
        float8 partner = intel_sub_group_shuffle_xor(v, mask);
        v = (lane & mask) ? (partner - v) : (v + partner);
    }
    v *= 0.08838834764831844f; /* rsqrt(128.0f) */
    float lmax = fmax(fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3))),
                      fmax(fmax(fabs(v.s4), fabs(v.s5)), fmax(fabs(v.s6), fabs(v.s7))));
    float d = sub_group_reduce_max(lmax) / 127.0f;
    float id = d != 0.0f ? (1.0f / d) : 0.0f;
    char8 cq = convert_char8_rte(v * id);
    vstore2(as_uint2(cq), lane, (__global uint *)(dp + 4));
    if (lane == 0) *(__global float *)dp = d;
}

/* Zero-SLM subgroup-8 Walsh-Hadamard 128 + Q8_128 quantization helper.
 * Each of 8 lanes holds 16 contiguous elements (v0 = [0..7], v1 = [8..15]). */
inline void had128_sg8_q8_128(float8 v0, float8 v1, int lane, __global uchar * restrict dp) {
    float8 p1_0 = (float8)(v0.s0 + v0.s1, v0.s0 - v0.s1, v0.s2 + v0.s3, v0.s2 - v0.s3,
                           v0.s4 + v0.s5, v0.s4 - v0.s5, v0.s6 + v0.s7, v0.s6 - v0.s7);
    float8 p1_1 = (float8)(v1.s0 + v1.s1, v1.s0 - v1.s1, v1.s2 + v1.s3, v1.s2 - v1.s3,
                           v1.s4 + v1.s5, v1.s4 - v1.s5, v1.s6 + v1.s7, v1.s6 - v1.s7);
    float8 p2_0 = (float8)(p1_0.s0 + p1_0.s2, p1_0.s1 + p1_0.s3, p1_0.s0 - p1_0.s2, p1_0.s1 - p1_0.s3,
                           p1_0.s4 + p1_0.s6, p1_0.s5 + p1_0.s7, p1_0.s4 - p1_0.s6, p1_0.s5 - p1_0.s7);
    float8 p2_1 = (float8)(p1_1.s0 + p1_1.s2, p1_1.s1 + p1_1.s3, p1_1.s0 - p1_1.s2, p1_1.s1 - p1_1.s3,
                           p1_1.s4 + p1_1.s6, p1_1.s5 + p1_1.s7, p1_1.s4 - p1_1.s6, p1_1.s5 - p1_1.s7);
    float8 a0 = (float8)(p2_0.s0 + p2_0.s4, p2_0.s1 + p2_0.s5, p2_0.s2 + p2_0.s6, p2_0.s3 + p2_0.s7,
                         p2_0.s0 - p2_0.s4, p2_0.s1 - p2_0.s5, p2_0.s2 - p2_0.s6, p2_0.s3 - p2_0.s7);
    float8 a1 = (float8)(p2_1.s0 + p2_1.s4, p2_1.s1 + p2_1.s5, p2_1.s2 + p2_1.s6, p2_1.s3 + p2_1.s7,
                         p2_1.s0 - p2_1.s4, p2_1.s1 - p2_1.s5, p2_1.s2 - p2_1.s6, p2_1.s3 - p2_1.s7);
    v0 = a0 + a1;
    v1 = a0 - a1;
    for (int mask = 1; mask <= 4; mask <<= 1) {
        float8 p0 = intel_sub_group_shuffle_xor(v0, mask);
        float8 p1 = intel_sub_group_shuffle_xor(v1, mask);
        v0 = (lane & mask) ? (p0 - v0) : (v0 + p0);
        v1 = (lane & mask) ? (p1 - v1) : (v1 + p1);
    }
    v0 *= 0.08838834764831844f; /* rsqrt(128.0f) */
    v1 *= 0.08838834764831844f;
    float8 av = fmax(fabs(v0), fabs(v1));
    float lmax = fmax(fmax(fmax(av.s0, av.s1), fmax(av.s2, av.s3)),
                      fmax(fmax(av.s4, av.s5), fmax(av.s6, av.s7)));
    float d = sub_group_reduce_max(lmax) / 127.0f;
    float id = d != 0.0f ? (1.0f / d) : 0.0f;
    char8 cq0 = convert_char8_rte(v0 * id);
    char8 cq1 = convert_char8_rte(v1 * id);
    vstore4((uint4)(as_uint2(cq0), as_uint2(cq1)), lane, (__global uint *)(dp + 4));
    if (lane == 0) *(__global float *)dp = d;
}

/* Zero-SLM subgroup-16 Walsh-Hadamard 128 + Q8_128 quantization from FP16 activations.
 * local_size = 128 (8 subgroups of 16), 8 blocks of 128 cols per WG. */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hadamard128_f16_q8_128(
    __global const half * restrict src,
    __global uchar * restrict dst_qa,
    __global const char * restrict sign,
    int ld_src, int qstride_bytes,
    int n_blk_total, int nk, int rep, int hd)
{
    const int blk_idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    const int t       = (int)get_group_id(1);
    if (blk_idx >= n_blk_total) return;
    const int lane    = get_sub_group_local_id();
    const int col     = blk_idx * 128 + lane * 8;
    __global const half *sp = src + (size_t)t * ld_src;
    float8 v;
    if (rep > 1) {
        int d = col % hd, kr = col / hd;
        int r = kr % rep, k = kr / rep;
        int src_col = (r * nk + k) * hd + d;
        v = convert_float8(vload8(0, sp + src_col));
    } else {
        v = convert_float8(vload8(0, sp + col));
    }
    if (sign) v *= convert_float8(vload8(0, sign + col));
    had128_sg16_q8_128(v, lane, dst_qa + (size_t)t * qstride_bytes + (size_t)blk_idx * 132);
}

/* Fused RMSNorm -> optional FP16 + Hadamard128 + Q8_128. local_size = 128 (8 subgroups of 16). */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rmsnorm_f16_had128_q8(
    __global const float * restrict x, int ldx,
    __global const float * restrict w,
    __global half * restrict ha, int ld_ha,
    __global uchar * restrict dst_qa, int qstride_bytes,
    __global const char * restrict sign,
    int n_tok, int E, float eps)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 16 + lane;
    __global const float *xt = x + (size_t)tok * ldx;
    float sum = 0.0f;
    for (int i = lid * 8; i < E; i += 1024) {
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
        float s = (lane < 8) ? slm_sum[lane] : 0.0f;
        float total = sub_group_reduce_add(s);
        if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = slm_sum[0];
    const int n_blk = E >> 7;
    __global half *ht = ha ? (ha + (size_t)tok * ld_ha) : 0;
    __global uchar *qt = dst_qa + (size_t)tok * qstride_bytes;
    for (int blk = sg_id; blk < n_blk; blk += 8) {
        const int col = blk * 128 + lane * 8;
        float8 norm = vload8(0, xt + col) * inv_rms * vload8(0, w + col);
        if (ht) vstore8(convert_half8(norm), 0, ht + col);
        if (sign) norm *= convert_float8(vload8(0, sign + col));
        had128_sg16_q8_128(norm, lane, qt + (size_t)blk * 132);
    }
}

/* Fused Add + RMSNorm (+ optional out_scale) -> optional FP16 + Hadamard128 + Q8_128.
 * local_size = 128 (8 subgroups of 16). */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void fused_add_rmsnorm_f16_had128_q8(
    __global float * restrict x, int ldx,
    __global const float * restrict res, int ld_res,
    __global const float * restrict post_w,
    __global const float * restrict next_w,
    __global half * restrict ha, int ld_ha,
    __global uchar * restrict dst_qa, int qstride_bytes,
    __global const char * restrict sign,
    int n_tok, int E, float eps, float out_scale)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;
    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 16 + lane;
    __global float *xt       = x   + (size_t)tok * ldx;
    __global const float *rt = res + (size_t)tok * ld_res;

    float inv_rms_res = 1.0f;
    if (post_w) {
        float sum_res = 0.0f;
        for (int i = lid * 8; i < E; i += 1024) {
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
            float s = (lane < 8) ? slm_sum[lane] : 0.0f;
            float total = sub_group_reduce_add(s);
            if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        inv_rms_res = slm_sum[0];
    }

    float sum_x = 0.0f;
    for (int i = lid * 8; i < E; i += 1024) {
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
        float s = (lane < 8) ? slm_sum[lane] : 0.0f;
        float total = sub_group_reduce_add(s);
        if (lane == 0) slm_sum[0] = rsqrt(total / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_rms_x = slm_sum[0];
    const int n_blk = E >> 7;
    __global half *ht = ha ? (ha + (size_t)tok * ld_ha) : 0;
    __global uchar *qt = dst_qa + (size_t)tok * qstride_bytes;
    for (int blk = sg_id; blk < n_blk; blk += 8) {
        const int col = blk * 128 + lane * 8;
        float8 norm = vload8(0, xt + col) * inv_rms_x * vload8(0, next_w + col);
        if (ht) vstore8(convert_half8(norm), 0, ht + col);
        if (sign) norm *= convert_float8(vload8(0, sign + col));
        had128_sg16_q8_128(norm, lane, qt + (size_t)blk * 132);
    }
}

/* Fused GDN per-head RMSNorm * SiLU(gate) + grouped head permutation + Hadamard128 + Q8_128.
 * S must be 128. local_size = 128 (8 subgroups of 16, 1 head per subgroup). */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gdn_norm_gate_had128_q8(
    __global const float * restrict o, int ld_o,
    __global const float * restrict z, int ld_z,
    __global const float * restrict nw,
    __global uchar * restrict dst_qa, int qstride_bytes,
    __global const char * restrict sign,
    int n_tok, int H_v, int nk, int rep, float eps)
{
    const int idx = (int)get_group_id(0) * 8 + get_sub_group_id();
    if (idx >= n_tok * H_v) return;
    const int lane   = get_sub_group_local_id();
    const int t      = idx / H_v;
    const int hv_out = idx - t * H_v;
    int hv_in = hv_out;
    if (rep > 1) {
        int r = hv_out % rep, k = hv_out / rep;
        hv_in = r * nk + k;
    }
    const int off_lane = lane * 8;
    float8 ov = vload8(0, o + (size_t)t * ld_o + (size_t)hv_in * 128 + off_lane);
    float8 zv = vload8(0, z + (size_t)t * ld_z + (size_t)hv_in * 128 + off_lane);
    float sum = dot(ov.s0123, ov.s0123) + dot(ov.s4567, ov.s4567);
    float inv = rsqrt(sub_group_reduce_add(sum) / 128.0f + eps);
    float8 res = (ov * inv) * vload8(0, nw + off_lane) * (zv * native_recip(1.0f + native_exp(-zv)));
    if (sign) res *= convert_float8(vload8(0, sign + hv_out * 128 + off_lane));
    had128_sg16_q8_128(res, lane, dst_qa + (size_t)t * qstride_bytes + (size_t)hv_out * 132);
}

/* Fused Gate + Up PTQ1_0 x Q8_128 INT8 XMX GEMM + SiLU/GELU*Up + Hadamard128 + Q8_128 epilogue.
 * local_size = 128 (16 subgroups of 8), 128 cols (= 1 had128 block) x 64 tokens per WG. */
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

/* General Walsh-Hadamard block transform on FP16 activations -> block_q8_128 output.
 * local_size = 128 (16 subgroups of 8), groupCountX = width / block_size, groupCountY = n_tok. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hadamard_f16_q8(
    __global const half * restrict src,
    __global uchar * restrict dst_qa,
    __global const char * restrict sign,
    int ld_src, int qstride_bytes,
    int block_size, int nk, int rep, int hd)
{
    __local float smem[4096];
    __local float smax[16];
    const int base  = (int)get_group_id(0) * block_size;
    const int t     = (int)get_group_id(1);
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    __global const half *sp = src + (size_t)t * ld_src;
    for (int i = lid; i < block_size; i += 128) {
        int col = base + i;
        int src_col = col;
        if (rep > 1) {
            int d = col % hd, kr = col / hd;
            int r = kr % rep, k = kr / rep;
            src_col = (r * nk + k) * hd + d;
        }
        float v = (float)sp[src_col];
        if (sign) v *= (float)sign[col];
        smem[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int span = 1; span < block_size; span <<= 1) {
        for (int pair = lid; pair < (block_size >> 1); pair += 128) {
            int k = (pair & ~(span - 1)) << 1;
            int j = pair & (span - 1);
            int idx0 = k + j, idx1 = idx0 + span;
            float a = smem[idx0], b = smem[idx1];
            smem[idx0] = a + b;
            smem[idx1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sc = rsqrt((float)block_size);
    const int nb_blk = block_size >> 7;
    __global uchar *dp = dst_qa + (size_t)t * qstride_bytes + (size_t)(base >> 7) * 132;
    for (int b = 0; b < nb_blk; b++) {
        float lmax = 0.0f;
        for (int i = lid; i < 128; i += 128) {
            float v = smem[b * 128 + i] * sc;
            smem[b * 128 + i] = v;
            lmax = fabs(v);
        }
        float sg_max = sub_group_reduce_max(lmax);
        if (lane == 0) smax[sg_id] = sg_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        float bmax = 0.0f;
        for (int s = 0; s < 16; s++) bmax = fmax(bmax, smax[s]);
        float d = bmax / 127.0f;
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        __global uchar *bp = dp + (size_t)b * 132;
        if (lid == 0) *(__global float *)bp = d;
        bp[4 + lid] = as_uchar(convert_char_rte(smem[b * 128 + lid] * id));
    }
}

/* Lossless BF16 x FP16 GEMM/GEMV: local_size = 128 (8 subgroups of 16), 8 rows x 1 token per WG. */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_bf16_f16(
    __global const ushort * restrict w_bf16,
    __global const half * restrict A,
    __global float * restrict Y,
    int out_rows, int K, int ld_a, int ldy, int n_tok)
{
    const int r    = (int)get_group_id(0) * 8 + get_sub_group_id();
    const int t    = (int)get_group_id(1);
    const int lane = get_sub_group_local_id();
    if (r >= out_rows || t >= n_tok) return;

    __global const ushort *wr = w_bf16 + (size_t)r * K;
    __global const half *at   = A + (size_t)t * ld_a;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 16) {
        float w = as_float((uint)wr[k] << 16);
        float a = convert_float(at[k]);
        acc = fma(w, a, acc);
    }
    float sum = sub_group_reduce_add(acc);
    if (lane == 0) Y[(size_t)t * ldy + r] = sum;
}

/* Qwen4exp Hyper-Connections & Shared Expert async kernels (zero host syncs). */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void q4_hc_norm_f16(
    __global const float * restrict res_hc,
    __global const float * restrict w_norm,
    __global float * restrict xn,
    __global half * restrict ha,
    int n_tok, int E, int hc, float eps)
{
    const int gid = (int)get_group_id(0);
    const int t = gid / hc;
    const int s = gid - t * hc;
    if (t >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const size_t base = (size_t)gid * E;
    __global const float *rp = res_hc + base;
    __global const float *wp = w_norm + (size_t)s * E;
    __global float *xp = xn + base;
    __global half  *hp = ha + base;

    float sum = 0.0f;
    for (int i = lid; i < E; i += 64) {
        float v = rp[i];
        sum = fma(v, v, sum);
    }
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_sum[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = rsqrt(tot / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_rms = slm_sum[0];
    for (int i = lid; i < E; i += 64) {
        float val = rp[i] * inv_rms * wp[i];
        xp[i] = val;
        hp[i] = convert_half(val);
    }
}

__kernel void q4_hc_silu_split_f16(
    __global const float * restrict lo_ij, int ld_lo,
    __global half * restrict ha,
    __global float * restrict inject_out,
    int n_tok, int lr, int hc, float inv_hc)
{
    const int t   = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (t >= n_tok) return;

    __global const float *row = lo_ij + (size_t)t * ld_lo;
    __global half *hp = ha + (size_t)t * lr;
    for (int i = lid; i < lr; i += 64) {
        float x = row[i] * inv_hc;
        hp[i] = convert_half(x / (1.0f + exp(-x)));
    }
    if (inject_out && lid < hc) {
        if (ld_lo >= lr + hc)
            inject_out[(size_t)t * hc + lid] = row[lr + lid] * inv_hc;
        else
            inject_out[(size_t)t * hc + lid] *= inv_hc;
    }
}

__kernel void q4_hc_mix_out(
    __global const float * restrict xn,
    __global const float * restrict gate,
    __global float * restrict mixed_out,
    __global half * restrict ha_out,
    int n_tok, int E, int hc, float inv_hc)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * E) return;
    const int t = gid / E;
    const int e = gid - t * E;
    const int hc_dim = hc * E;
    __global const float *xp = xn   + (size_t)t * hc_dim + e;
    __global const float *gp = gate + (size_t)t * hc_dim + e;

    float acc = 0.0f;
    for (int s = 0; s < hc; s++) {
        float g = gp[(size_t)s * E];
        float sig = 1.0f / (1.0f + exp(-g));
        acc = fma(xp[(size_t)s * E], sig, acc);
    }
    acc *= inv_hc;
    mixed_out[gid] = acc;
    if (ha_out) ha_out[gid] = convert_half(acc);
}

__kernel void q4_hc_combine(
    __global float * restrict res_hc,
    __global const float * restrict block_out,
    __global const float * restrict inject,
    int n_tok, int E, int hc)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * E) return;
    const int t = gid / E;
    const int e = gid - t * E;
    const float bo = block_out[gid];
    __global float *rp = res_hc + (size_t)t * hc * E + e;
    __global const float *ij = inject + (size_t)t * hc;
    for (int s = 0; s < hc; s++) {
        float sc = 2.0f / (1.0f + exp(-ij[s]));
        rp[(size_t)s * E] = fma(bo, sc, rp[(size_t)s * E]);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void q4_shexp_gate_add(
    __global float * restrict out,
    __global const float * restrict cur,
    __global const float * restrict gate_inp,
    __global const float * restrict sh_out,
    int n_tok, int E)
{
    const int t = (int)get_group_id(0);
    if (t >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    const size_t off = (size_t)t * E;
    __global const float *xp = cur + off;
    float sum = 0.0f;
    for (int i = lid; i < E; i += 64)
        sum = fma(gate_inp[i], xp[i], sum);
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_sum[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = 1.0f / (1.0f + exp(-tot));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float sg = slm_sum[0];
    __global float *op = out + off;
    __global const float *sp = sh_out + off;
    for (int i = lid; i < E; i += 64)
        op[i] = fma(sg, sp[i], op[i]);
}

__kernel void q4_qsa_copy_kraw(
    __global const float * restrict idx_k,
    __global float * restrict k_raw,
    int pos0, int n_tok, int ID)
{
    const int gid = (int)get_global_id(0);
    const int total = n_tok * ID;
    if (gid >= total) return;
    k_raw[(size_t)pos0 * ID + (size_t)gid] = idx_k[gid];
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void q4_qsa_pool_norm_rope(
    __global const float * restrict k_raw,
    __global float * restrict k_pool,
    __global const float * restrict w_norm,
    __global const float * restrict inv_freq,
    int b0, int KP, int ID, int r_dim, float eps)
{
    __local float slm_sum[8];
    __local float slm_x[256];

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int b     = b0 + (int)get_group_id(0);
    const float inv_kp = 1.0f / (float)KP;

    float ss = 0.0f;
    for (int i = lid; i < ID; i += 64) {
        float acc = 0.0f;
        for (int m = 0; m < KP; m++)
            acc += k_raw[(size_t)(b * KP + m) * ID + i];
        float v = acc * inv_kp;
        slm_x[i] = v;
        ss = fma(v, v, ss);
    }
    float sg_ss = sub_group_reduce_add(ss);
    if (lane == 0) slm_sum[sg_id] = sg_ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) slm_sum[0] = rsqrt(tot / (float)ID + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_rms = slm_sum[0];
    for (int i = lid; i < ID; i += 64)
        slm_x[i] = slm_x[i] * inv_rms * w_norm[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int r2 = r_dim >> 1;
    const float fpos = (float)(b * KP);
    __global float *dst = k_pool + (size_t)b * ID;
    for (int j = lid; j < r2; j += 64) {
        float ang = fpos * inv_freq[j];
        float cs = cos(ang), sn = sin(ang);
        float x0 = slm_x[j], x1 = slm_x[j + r2];
        dst[j]      = x0 * cs - x1 * sn;
        dst[j + r2] = x0 * sn + x1 * cs;
    }
    for (int i = r_dim + lid; i < ID; i += 64)
        dst[i] = slm_x[i];
}

/* ==================== Vision Encoder GPU Kernels ==================== */

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_layernorm_f16(
    __global const float * restrict x,
    __global const float * restrict w,
    __global const float * restrict b,
    __global half * restrict dst_f16,
    int n_tok, int E, float eps)
{
    __local float slm_s[8];
    __local float slm_q[8];
    const int t = (int)get_group_id(0);
    if (t >= n_tok) return;
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    __global const float *xp = x + (size_t)t * E;
    float sum = 0.0f;
    for (int i = lid; i < E; i += 64) sum += xp[i];
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_s[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_s[lane]);
        if (lane == 0) slm_s[0] = tot / (float)E;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float mean = slm_s[0];
    float var = 0.0f;
    for (int i = lid; i < E; i += 64) {
        float d = xp[i] - mean;
        var = fma(d, d, var);
    }
    float sg_var = sub_group_reduce_add(var);
    if (lane == 0) slm_q[sg_id] = sg_var;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_q[lane]);
        if (lane == 0) slm_q[0] = rsqrt(tot / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_std = slm_q[0];
    __global half *dp = dst_f16 + (size_t)t * E;
    for (int i = lid; i < E; i += 64) {
        float v = (xp[i] - mean) * inv_std * w[i] + b[i];
        dp[i] = convert_half(v);
    }
}

__kernel void vis_bias_gelu_f16(
    __global const float * restrict src,
    __global const float * restrict bias,
    __global half * restrict dst_f16,
    int n_tok, int D, int use_erf)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * D) return;
    const int d = gid % D;
    float g = src[gid] + (bias ? bias[d] : 0.0f);
    float y = use_erf
        ? (0.5f * g * (1.0f + erf(g * 0.7071067811865475f)))
        : (0.5f * g * (1.0f + tanh(0.79788456f * g * (1.0f + 0.044715f * g * g))));
    dst_f16[gid] = convert_half(y);
}

__kernel void vis_bias_add_res(
    __global float * restrict x,
    __global const float * restrict src,
    __global const float * restrict bias,
    int n_tok, int E)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * E) return;
    const int e = gid % E;
    x[gid] += src[gid] + (bias ? bias[e] : 0.0f);
}

__kernel void vis_add_bias_f32(
    __global float * restrict dst,
    __global const float * restrict bias,
    int n_tok, int D)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_tok * D) return;
    dst[gid] += bias[gid % D];
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_qkv_prep_rope(
    __global const float * restrict qkv_in,
    __global const float * restrict qkv_b,
    __global float * restrict q,
    __global float * restrict k,
    __global float * restrict v,
    __global const float * restrict q_norm,
    __global const float * restrict k_norm,
    int np, int wp, int H, int KV, int D, float eps, int is_fused)
{
    __local float slm_vec[128];
    __local float slm_sum[8];
    const int p = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    if (p >= np || h >= H) return;
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int y = p / wp;
    const int x = p - y * wp;
    const int E = H * D;
    const int qd = D >> 1;
    const int hq = qd >> 1;

    /* Q */
    __global float *qh = q + ((size_t)p * H + h) * D;
    for (int d = lid; d < D; d += 64) {
        slm_vec[d] = is_fused ? (qkv_in[(size_t)p * (3 * E) + h * D + d] + qkv_b[h * D + d]) : qh[d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!is_fused && q_norm) {
        float ss = 0.0f;
        for (int d = lid; d < D; d += 64) ss = fma(slm_vec[d], slm_vec[d], ss);
        float sgs = sub_group_reduce_add(ss);
        if (lane == 0) slm_sum[sg_id] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_id == 0) {
            float tot = sub_group_reduce_add(slm_sum[lane]);
            if (lane == 0) slm_sum[0] = rsqrt(tot / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv = slm_sum[0];
        for (int d = lid; d < D; d += 64) slm_vec[d] *= inv * q_norm[d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = lid; i < hq; i += 64) {
        float freq = pow(10000.0f, -2.0f * (float)i / (float)qd);
        float ay = (float)y * freq, cy = cos(ay), sy = sin(ay);
        float y0 = slm_vec[i], y1 = slm_vec[i + qd];
        slm_vec[i]      = y0 * cy - y1 * sy;
        slm_vec[i + qd] = y0 * sy + y1 * cy;
        float ax = (float)x * freq, cx = cos(ax), sx = sin(ax);
        float x0 = slm_vec[hq + i], x1 = slm_vec[hq + i + qd];
        slm_vec[hq + i]      = x0 * cx - x1 * sx;
        slm_vec[hq + i + qd] = x0 * sx + x1 * cx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = lid; d < D; d += 64) qh[d] = slm_vec[d];

    /* K (and V if fused) */
    if (h < KV) {
        barrier(CLK_LOCAL_MEM_FENCE);
        __global float *kh = k + ((size_t)p * KV + h) * D;
        for (int d = lid; d < D; d += 64) {
            slm_vec[d] = is_fused ? (qkv_in[(size_t)p * (3 * E) + E + h * D + d] + qkv_b[E + h * D + d]) : kh[d];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!is_fused && k_norm) {
            float ss = 0.0f;
            for (int d = lid; d < D; d += 64) ss = fma(slm_vec[d], slm_vec[d], ss);
            float sgs = sub_group_reduce_add(ss);
            if (lane == 0) slm_sum[sg_id] = sgs;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg_id == 0) {
                float tot = sub_group_reduce_add(slm_sum[lane]);
                if (lane == 0) slm_sum[0] = rsqrt(tot / (float)D + eps);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float inv = slm_sum[0];
            for (int d = lid; d < D; d += 64) slm_vec[d] *= inv * k_norm[d];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int i = lid; i < hq; i += 64) {
            float freq = pow(10000.0f, -2.0f * (float)i / (float)qd);
            float ay = (float)y * freq, cy = cos(ay), sy = sin(ay);
            float y0 = slm_vec[i], y1 = slm_vec[i + qd];
            slm_vec[i]      = y0 * cy - y1 * sy;
            slm_vec[i + qd] = y0 * sy + y1 * cy;
            float ax = (float)x * freq, cx = cos(ax), sx = sin(ax);
            float x0 = slm_vec[hq + i], x1 = slm_vec[hq + i + qd];
            slm_vec[hq + i]      = x0 * cx - x1 * sx;
            slm_vec[hq + i + qd] = x0 * sx + x1 * cx;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int d = lid; d < D; d += 64) kh[d] = slm_vec[d];
        if (is_fused) {
            __global float *vh = v + ((size_t)p * KV + h) * D;
            for (int d = lid; d < D; d += 64)
                vh[d] = qkv_in[(size_t)p * (3 * E) + 2 * E + h * D + d] + qkv_b[2 * E + h * D + d];
        }
    }
}

/* Bidirectional online-softmax ViT FlashAttention: 8 query tokens/WG (64 threads = 8 SIMD8), BK=16 SLM. */
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_attn_bidir_f16(
    __global const float * restrict q,
    __global const float * restrict k,
    __global const float * restrict v,
    __global half * restrict out_f16,
    int np, int H, int KV, int D, float scale)
{
    __local float slm_k[16 * 128];
    __local float slm_v[16 * 128];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int p     = (int)get_group_id(0) * 8 + sg_id;
    const int h     = (int)get_group_id(1);
    const int kvh   = h / (H / KV);
    const int nd    = (D + 7) >> 3;

    float qv[16];
    float acc[16];
    for (int c = 0; c < 16; c++) { qv[c] = 0.0f; acc[c] = 0.0f; }
    if (p < np) {
        __global const float *qp = q + ((size_t)p * H + h) * D;
        for (int c = 0; c < nd; c++) {
            int d = c * 8 + lane;
            if (d < D) qv[c] = qp[d];
        }
    }

    float m = -INFINITY;
    float l = 0.0f;
    const size_t kv_stride = (size_t)KV * D;
    const size_t kv_hoff   = (size_t)kvh * D;

    for (int k0 = 0; k0 < np; k0 += 16) {
        const int bk = np - k0 < 16 ? np - k0 : 16;
        const int tot = bk * D;
        for (int idx = lid; idx < tot; idx += 64) {
            int j = idx / D;
            int d = idx - j * D;
            size_t off = (size_t)(k0 + j) * kv_stride + kv_hoff + d;
            slm_k[idx] = k[off];
            slm_v[idx] = v[off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (p < np) {
            for (int j = 0; j < bk; j++) {
                const int base = j * D;
                float dot = 0.0f;
                for (int c = 0; c < nd; c++) {
                    int d = c * 8 + lane;
                    if (d < D) dot = fma(qv[c], slm_k[base + d], dot);
                }
                float s = sub_group_reduce_add(dot) * scale;
                if (s > m) {
                    float alpha = exp(m - s);
                    l = l * alpha + 1.0f;
                    m = s;
                    for (int c = 0; c < nd; c++) {
                        int d = c * 8 + lane;
                        if (d < D) acc[c] = fma(acc[c], alpha, slm_v[base + d]);
                    }
                } else {
                    float beta = exp(s - m);
                    l += beta;
                    for (int c = 0; c < nd; c++) {
                        int d = c * 8 + lane;
                        if (d < D) acc[c] = fma(beta, slm_v[base + d], acc[c]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (p < np) {
        float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
        __global half *op = out_f16 + ((size_t)p * H + h) * D;
        for (int c = 0; c < nd; c++) {
            int d = c * 8 + lane;
            if (d < D) op[d] = convert_half(acc[c] * inv_l);
        }
    }
}

/* XMX-accelerated bidirectional ViT FlashAttention: 64 query tokens/WG (8 SIMD8, 8 tok/SG), BK=16, D%16==0, D<=128. */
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
            ushort h_ev = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e)     : intel_sub_group_shuffle(up1, src_e));
            ushort h_od = (ushort)((lane < 4) ? intel_sub_group_shuffle(up0, src_e + 1) : intel_sub_group_shuffle(up1, src_e + 1));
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

__kernel void vis_conv2d_spatial_f16(
    __global const float * restrict in,
    __global const float * restrict w,
    __global half * restrict out_f16,
    int hp, int wp, int E)
{
    const int gid = (int)get_global_id(0);
    const int np = hp * wp;
    if (gid >= np * E) return;
    const int p  = gid / E;
    const int ch = gid - p * E;
    const int pr = p / wp;
    const int pc = p - pr * wp;

    __global const float *wc = w + (size_t)ch * 9;
    float acc = 0.0f;
    for (int ky = 0; ky < 3; ky++) {
        int nr = pr + ky - 1;
        if (nr < 0 || nr >= hp) continue;
        for (int kx = 0; kx < 3; kx++) {
            int nc = pc + kx - 1;
            if (nc < 0 || nc >= wp) continue;
            __global const float *nb = in + (size_t)(nr * wp + nc) * (3 * E);
            float bx = nb[ch] * nb[2 * E + ch];
            acc = fma(bx, wc[ky * 3 + kx], acc);
        }
    }
    float cval = in[(size_t)p * (3 * E) + E + ch];
    out_f16[gid] = convert_half(cval * acc);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vis_merge_norm_f16(
    __global const float * restrict x,
    __global const float * restrict norm_w,
    __global const float * restrict norm_b,
    __global half * restrict out_f16,
    int hp, int wp, int E, int ms, float eps)
{
    __local float slm_s[8];
    __local float slm_q[8];
    const int p = (int)get_group_id(0);
    const int np = hp * wp;
    if (p >= np) return;
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;

    __global const float *xp = x + (size_t)p * E;
    float sum = 0.0f;
    for (int i = lid; i < E; i += 64) sum += xp[i];
    float sg_sum = sub_group_reduce_add(sum);
    if (lane == 0) slm_s[sg_id] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_s[lane]);
        if (lane == 0) slm_s[0] = tot / (float)E;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float mean = slm_s[0];
    float var = 0.0f;
    for (int i = lid; i < E; i += 64) {
        float d = xp[i] - mean;
        var = fma(d, d, var);
    }
    float sg_var = sub_group_reduce_add(var);
    if (lane == 0) slm_q[sg_id] = sg_var;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(slm_q[lane]);
        if (lane == 0) slm_q[0] = rsqrt(tot / (float)E + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv_std = slm_q[0];
    const int pr = p / wp, pc = p - pr * wp;
    const int mw = wp / ms;
    const int mr = pr / ms, mc = pc / ms;
    const int dr = pr - mr * ms, dc = pc - mc * ms;
    const int merged_dim = E * ms * ms;
    __global half *dp = out_f16 + (size_t)(mr * mw + mc) * merged_dim + (size_t)(dr * ms + dc) * E;
    for (int i = lid; i < E; i += 64) {
        float v = (xp[i] - mean) * inv_std * norm_w[i] + norm_b[i];
        dp[i] = convert_half(v);
    }
}
