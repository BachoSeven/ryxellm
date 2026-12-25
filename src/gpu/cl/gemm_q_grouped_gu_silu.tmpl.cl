__attribute__((intel_reqd_sub_group_size(8)))
__kernel void @KERNEL_NAME@(
    __global const uchar *g_wqs_base, __global const half *g_wd_base,
    __global const uchar *u_wqs_base, __global const half *u_wd_base,
    __global half *h_out,
    __global const half * restrict A,
    __global const int4 * restrict tiles,
    __global const int * restrict n_tiles_ptr,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb, int ld_a@EXTRA_PARAMS@)
{
    const int tile_idx = (int)get_group_id(1);
    if (tile_idx >= n_tiles_ptr[0]) return;
    __local uint slm_a_lo[4][@NT_TILES@ * 64];
    __local uint slm_a_hi[4][@NT_TILES@ * 64];
    __local half slm_iq4[16];
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id(), lid = sg_id * 8 + lane;
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_iq4[lid] = (half)kv[lid];
    }
    const int4 td = tiles[tile_idx];
    const int exp_id = td.s0, tb = td.s1 + td.s3;
    const int nbt = td.s2 - td.s3 < @NT_TOK@ ? td.s2 - td.s3 : @NT_TOK@;
    const int nt_tiles = (nbt + 7) >> 3;
    const int g0 = ((int)get_group_id(0) * @NSG@ + sg_id) * 2;
    const int valid_g0 = (g0 * 8 < out_rows), valid_g1 = (g0 * 8 + 8 < out_rows);
    __global const uint *g_wp0 = (__global const uint *)(g_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *g_wp1 = g_wp0 + (size_t)nb * 32;
    __global const half *g_dp0 = g_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *g_dp1 = g_dp0 + (size_t)nb * 8;
    __global const uint *u_wp0 = (__global const uint *)(u_wqs_base + (size_t)exp_id * (size_t)wqs_stride + (size_t)g0 * nb * 128);
    __global const uint *u_wp1 = u_wp0 + (size_t)nb * 32;
    __global const half *u_dp0 = u_wd_base + (size_t)exp_id * (size_t)wd_stride + (size_t)g0 * nb * 8;
    __global const half *u_dp1 = u_dp0 + (size_t)nb * 8;
@ACC_DECLS@
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int bk = nb - b0 < 4 ? nb - b0 : 4;
        for (int idx = lid; idx < @IDX_LIM@; idx += @WG_SIZE@) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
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
                uint4 pk0 = intel_sub_group_block_read4(g_wp0 + (size_t)b * 32);
                float ws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp0 + (size_t)b * 8)));
                int8 bf0_lo = unpack_iq4nl_lo_to_f16_b(pk0, slm_iq4);
                int8 bf0_hi = unpack_iq4nl_hi_to_f16_b(pk0, slm_iq4);
                uint4 upk0 = intel_sub_group_block_read4(u_wp0 + (size_t)b * 32);
                float uws0 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp0 + (size_t)b * 8)));
                int8 ubf0_lo = unpack_iq4nl_lo_to_f16_b(upk0, slm_iq4);
                int8 ubf0_hi = unpack_iq4nl_hi_to_f16_b(upk0, slm_iq4);
@DPAS_G0@
                if (valid_g1) {
                    uint4 pk1 = intel_sub_group_block_read4(g_wp1 + (size_t)b * 32);
                    float ws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(g_dp1 + (size_t)b * 8)));
                    int8 bf1_lo = unpack_iq4nl_lo_to_f16_b(pk1, slm_iq4);
                    int8 bf1_hi = unpack_iq4nl_hi_to_f16_b(pk1, slm_iq4);
                    uint4 upk1 = intel_sub_group_block_read4(u_wp1 + (size_t)b * 32);
                    float uws1 = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(u_dp1 + (size_t)b * 8)));
                    int8 ubf1_lo = unpack_iq4nl_lo_to_f16_b(upk1, slm_iq4);
                    int8 ubf1_hi = unpack_iq4nl_hi_to_f16_b(upk1, slm_iq4);
@DPAS_G1@
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
@EXTRA_SETUP@@WRITE_TILES@
}
