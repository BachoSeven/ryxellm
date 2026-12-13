// @@SECTION: rmsnorm@@
__attribute__((intel_reqd_sub_group_size(@SG_SIZE@)))
__kernel void @KERNEL_NAME@(
@PARAMS@)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * @SG_SIZE@ + lane;
    __global const float *xt = x + (size_t)tok * ldx;

    float sum = 0.0f;
    for (int i = lid * 8; i < E; i += @WG_VEC8_STEP@) {
        float8 v = vload8(0, xt + i);
        sum += dot(v.s0123, v.s0123) + dot(v.s4567, v.s4567);
    }
    const float inv_rms = rsqrt(@REDUCE_FN@(sum, sg_id, lane, slm_sum) / (float)E + eps);

@EPILOGUE@
}

// @@SECTION: fused_add_rmsnorm@@
__attribute__((intel_reqd_sub_group_size(@SG_SIZE@)))
__kernel void @KERNEL_NAME@(
@PARAMS@)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __local float slm_sum[8];
    const int sg_id = get_sub_group_id();
    const int lane  = get_sub_group_local_id();
    const int lid   = sg_id * @SG_SIZE@ + lane;
    __global float *xt       = x   + (size_t)tok * ldx;
    __global const float *rt = res + (size_t)tok * ld_res;

    float inv_rms_res = 1.0f;
    if (post_w) {
        float sum_res = 0.0f;
        for (int i = lid * 8; i < E; i += @WG_VEC8_STEP@) {
            float8 r = vload8(0, rt + i);
            sum_res += dot(r.s0123, r.s0123) + dot(r.s4567, r.s4567);
        }
        inv_rms_res = rsqrt(@REDUCE_FN@(sum_res, sg_id, lane, slm_sum) / (float)E + eps);
    }

    float sum_x = 0.0f;
    for (int i = lid * 8; i < E; i += @WG_VEC8_STEP@) {
        float8 v = vload8(0, xt + i);
        float8 r = vload8(0, rt + i);
        float8 new_v = post_w ? ((v + (r * inv_rms_res) * vload8(0, post_w + i)) * out_scale)
                              : ((v + r) * out_scale);
        vstore8(new_v, 0, xt + i);
        sum_x += dot(new_v.s0123, new_v.s0123) + dot(new_v.s4567, new_v.s4567);
    }
    const float inv_rms_x = rsqrt(@REDUCE_FN@(sum_x, sg_id, lane, slm_sum) / (float)E + eps);

@EPILOGUE@
}

// @@SECTION: silu_mul@@
@ATTR@
__kernel void @KERNEL_NAME@(
    __global const float *gate, int ld_gate,
    __global const float *up,   int ld_up,
@DST_PARAM@
    int n_tok, int FF, int act_type)
{
    const int tok = (int)get_group_id(0);
    if (tok >= n_tok) return;

    __global const float *gt = gate + (size_t)tok * ld_gate;
    __global const float *ut = up   + (size_t)tok * ld_up;
@BODY@
}

// @@SECTION: hadamard@@
__kernel void @KERNEL_NAME@(
    __global const @ELEM_T@ * restrict src,
    __global @ELEM_T@ * restrict dst,
    __global const char * restrict sign,
    int ld_src, int ld_dst,
    int block_size, int nk, int rep, int hd)
{
    __local float smem[4096];
    const int base = (int)get_group_id(0) * block_size;
    const int t    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    __global const @ELEM_T@ *sp = src + (size_t)t * ld_src;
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
    __global @ELEM_T@ *dp = dst + (size_t)t * ld_dst + base;
    for (int i = lid; i < block_size; i += 256)
        dp[i] = (@ELEM_T@)(smem[i] * sc);
}
