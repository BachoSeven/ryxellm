/* Specialized & shared-macro XMX quantized GEMM kernels (gate+up fused, 2D SLM, PTQ1_0). */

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
 * Specialized XMX GEMM kernels (gate+up fused, 2D SLM, PTQ1_0).
 * ============================================================================ */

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

