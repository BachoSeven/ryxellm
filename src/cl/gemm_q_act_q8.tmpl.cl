__attribute__((intel_reqd_sub_group_size(8)))
__kernel void @KERNEL_NAME@(
    __global const uchar *wqs0, __global const half *wd0, __global float *y0,
    __global const uchar *wqs1, __global const half *wd1, __global float *y1,
    __global const uchar *wqs2, __global const half *wd2, __global float *y2,
    __global const uchar *wqs3, __global const half *wd3, __global float *y3,
    __global const uchar * restrict qa_bytes,
    int4 wg_end, int4 out_rows4, int4 ldy4,
    int nb, int qstride_bytes, int n_tok)
{
    __local uint  slm_q[@BK_STEP@][@NT_TILES@ * 64];
    __local float slm_d[@BK_STEP@][@NT_TOK@];
@EXTRA_SLM_DECL@
@SWIZZLE_SETUP@
    SELECT_TASK(_sw_r);

    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
    const int g0    = (local_wg * @NSG@ + sg_id) * 2;
    const int tb    = _sw_t * @NT_TOK@;
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nbt = n_tok - tb < @NT_TOK@ ? n_tok - tb : @NT_TOK@;
    const int nt_tiles = (nbt + 7) >> 3;

    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * (@WP_STRIDE@));
    __global const uint *wp1 = wp0 + (@WP_STRIDE@) / 4;
    __global const half *dp0 = wd + (size_t)g0 * (@DP_STRIDE@);
    __global const half *dp1 = dp0 + (@DP_STRIDE@);

@ACC_DECLS@

    for (int b0 = 0; b0 < nb; b0 += @BK_STEP@) {
        const int bk = nb - b0 < @BK_STEP@ ? nb - b0 : @BK_STEP@;
        for (int idx = lid; idx < @IDX_LIM@; idx += @WG_SIZE@) {
            int bi = idx & (@BK_STEP@ - 1);
            int ti = idx >> @IDX_SHIFT@;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (bi < bk && ti < nbt) {
                __global const uchar *ab = qa_bytes + (size_t)(tb + ti) * qstride_bytes + (size_t)(b0 + bi) * 40;
                float da_v = *(__global const float *)ab;
                slm_d[bi][ti] = da_v;
@EXTRA_SLM_LOAD@
                uint8 qu = as_uint8(vload16(0, (__global const ushort *)(ab + 6)));
                vstore8(qu, 0, &slm_q[bi][qoff]);
            } else if (bi < bk) {
                slm_d[bi][ti] = 0.0f;
@EXTRA_SLM_ZERO@
                vstore8((uint8)0, 0, &slm_q[bi][qoff]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            for (int bi = 0; bi < bk; bi++) {
                const int b = b0 + bi;
                @WB_TYPE@ wb0; float ws0, wm0;
@LOAD_W0@
                if (valid_g1) {
                    @WB_TYPE@ wb1; float ws1, wm1;
@LOAD_W1@
@DPAS_PAIR_LOOP@
                } else {
@DPAS_SINGLE_LOOP@
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
@WRITE_TILES@
}
