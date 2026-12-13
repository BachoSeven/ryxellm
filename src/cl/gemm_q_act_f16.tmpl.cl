__attribute__((intel_reqd_sub_group_size(8)))
__kernel void @KERNEL_NAME@(
@KERNEL_PARAMS@)
{
@EARLY_RETURN@
    __local uint slm_a_lo[4][@NT_TILES@ * 64];
    __local uint slm_a_hi[4][@NT_TILES@ * 64];
@EXTRA_SLM_DECL@

@TASK_SETUP@
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * 8 + lane;
@LUT_INIT@
@TILE_SETUP@
    const int valid_g0 = (g0 * 8 < out_rows);
    const int valid_g1 = (g0 * 8 + 8 < out_rows);
    const int nt_tiles = (nbt + 7) >> 3;

@WEIGHT_PTRS@

@ACC_DECLS@

@OUTER_LOOP_BEGIN@
        for (int idx = lid; idx < @IDX_LIM@; idx += @WG_SIZE@) {
            int bi = idx & 3, ti = idx >> 2;
            int tile = ti >> 3, tm = ti & 7;
            int qoff = (tile << 6) | (tm << 3);
            if (@BK_COND@ && ti < nbt) {
                __global const uint *ap = (__global const uint *)(A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32);
                uint8 lo_u = vload8(0, ap);
                uint8 hi_u = vload8(0, ap + 8);
                vstore8(lo_u, 0, &slm_a_lo[bi][qoff]);
                vstore8(hi_u, 0, &slm_a_hi[bi][qoff]);
@ASUM_LOAD@
            } else if (@BK_COND@) {
                vstore8((uint8)0, 0, &slm_a_lo[bi][qoff]);
                vstore8((uint8)0, 0, &slm_a_hi[bi][qoff]);
@ASUM_ZERO@
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi = 0; bi < @BK_VAR@; bi++) {
@LOAD_W2@
@DPAS_STEP2@
                }
            } else {
                for (int bi = 0; bi < @BK_VAR@; bi++) {
@LOAD_W1@
@DPAS_STEP1@
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
@OUTER_LOOP_END@
    if (!valid_g0) return;
    const int row0 = g0 * 8 + lane, row1 = row0 + 8;
@WRITE_TILES@
}
