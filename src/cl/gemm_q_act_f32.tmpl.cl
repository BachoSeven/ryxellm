__attribute__((intel_reqd_sub_group_size(8)))
__kernel void @KERNEL_NAME@(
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
@EXTRA_SLM_DECL@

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

@WEIGHT_PTRS@

    float8 s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f, s04 = 0.0f, s05 = 0.0f, s06 = 0.0f, s07 = 0.0f;
    float8 s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f, s16 = 0.0f, s17 = 0.0f;

@OUTER_LOOP_BEGIN@
        int bi = lid & 1, ti = lid >> 1;
        int tile = ti >> 3, tm = ti & 7;
        int qoff = (tile << 6) | (tm << 3);
        if (@BK_COND@ && ti < nbt) {
            __global const float *ap = A + (size_t)(tb + ti) * ld_a + (size_t)(b0 + bi) * 32;
@F32_SLM_LOAD@
        } else if (@BK_COND@) {
            ZERO_F32_SPLIT_SLM(bi, qoff);
@ASUM_ZERO@
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid_g0) {
            if (valid_g1) {
                for (int bi2 = 0; bi2 < @BK_VAR@; bi2++) {
@LOAD_W2@
@DPAS_STEP2@
                }
            } else {
                for (int bi2 = 0; bi2 < @BK_VAR@; bi2++) {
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
