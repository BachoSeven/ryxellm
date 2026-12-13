/* Subgroup-reduction n=1 GEMV kernels for repacked IQ4_NL, Q4_1, and Q8_0 weights (xe-lp compatible). */

static inline void gemv_init_iq4_lut(int lid, __local half *slm_lut) {
    if (lid < 16) {
        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        slm_lut[lid] = (half)kv[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline float gemv_iq4_nl_chunk_dot(uint q, half4 x_lo, half4 x_hi, __local const half *slm_lut) {
    half s = slm_lut[q & 15u] * x_lo.s0
           + slm_lut[(q >> 8) & 15u] * x_lo.s1
           + slm_lut[(q >> 16) & 15u] * x_lo.s2
           + slm_lut[(q >> 24) & 15u] * x_lo.s3
           + slm_lut[(q >> 4) & 15u] * x_hi.s0
           + slm_lut[(q >> 12) & 15u] * x_hi.s1
           + slm_lut[(q >> 20) & 15u] * x_hi.s2
           + slm_lut[(q >> 28) & 15u] * x_hi.s3;
    return (float)s;
}

static inline float gemv_q4_1_chunk_dot(uint q, half4 x_lo, half4 x_hi) {
    float s = (float)(q & 15u) * (float)x_lo.s0
            + (float)((q >> 8) & 15u) * (float)x_lo.s1
            + (float)((q >> 16) & 15u) * (float)x_lo.s2
            + (float)((q >> 24) & 15u) * (float)x_lo.s3
            + (float)((q >> 4) & 15u) * (float)x_hi.s0
            + (float)((q >> 12) & 15u) * (float)x_hi.s1
            + (float)((q >> 20) & 15u) * (float)x_hi.s2
            + (float)((q >> 28) & 15u) * (float)x_hi.s3;
    return s;
}

static inline float gemv_q8_0_chunk_dot(int q, half4 xv) {
    char4 q4 = as_char4(q);
    return (float)q4.s0 * (float)xv.s0
         + (float)q4.s1 * (float)xv.s1
         + (float)q4.s2 * (float)xv.s2
         + (float)q4.s3 * (float)xv.s3;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_iq4_nl_f16_grouped_gu_silu(
    __global const uchar *g_wqs_base, __global const half *g_wd_base,
    __global const uchar *u_wqs_base, __global const half *u_wd_base,
    __global half *h_out,
    __global const half * restrict x_f16,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb)
{
    const int g = (int)get_group_id(0);
    const int k = (int)get_group_id(1);
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    const int lid = sg_id * 16 + lane;
    const int r = lane & 7, c_off = lane >> 3;

    __local half slm_lut[16];
    __local float slm_g[4][8];
    __local float slm_u[4][8];
    gemv_init_iq4_lut(lid, slm_lut);

    __global const uint *g_wp = (__global const uint *)(g_wqs_base + (size_t)k * (size_t)wqs_stride + (size_t)g * nb * 128);
    __global const half *g_dp = g_wd_base + (size_t)k * (size_t)wd_stride + (size_t)g * nb * 8;
    __global const uint *u_wp = (__global const uint *)(u_wqs_base + (size_t)k * (size_t)wqs_stride + (size_t)g * nb * 128);
    __global const half *u_dp = u_wd_base + (size_t)k * (size_t)wd_stride + (size_t)g * nb * 8;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = sg_id; b < nb; b += 4) {
        __global const half *xb = x_f16 + (size_t)b * 32;
        half4 x_lo0 = vload4(0, xb + c_off * 4);
        half4 x_hi0 = vload4(0, xb + 16 + c_off * 4);
        half4 x_lo1 = vload4(0, xb + 8 + c_off * 4);
        half4 x_hi1 = vload4(0, xb + 24 + c_off * 4);

        uint gq0 = g_wp[(size_t)b * 32 + lane];
        uint gq1 = g_wp[(size_t)b * 32 + 16 + lane];
        uint uq0 = u_wp[(size_t)b * 32 + lane];
        uint uq1 = u_wp[(size_t)b * 32 + 16 + lane];

        float gs = gemv_iq4_nl_chunk_dot(gq0, x_lo0, x_hi0, slm_lut)
                 + gemv_iq4_nl_chunk_dot(gq1, x_lo1, x_hi1, slm_lut);
        float us = gemv_iq4_nl_chunk_dot(uq0, x_lo0, x_hi0, slm_lut)
                 + gemv_iq4_nl_chunk_dot(uq1, x_lo1, x_hi1, slm_lut);

        acc_g = fma((float)g_dp[(size_t)b * 8 + r], gs, acc_g);
        acc_u = fma((float)u_dp[(size_t)b * 8 + r], us, acc_u);
    }

    float g_pair = acc_g + intel_sub_group_shuffle_down(acc_g, acc_g, 8);
    float u_pair = acc_u + intel_sub_group_shuffle_down(acc_u, acc_u, 8);
    if (lane < 8) {
        slm_g[sg_id][lane] = g_pair;
        slm_u[sg_id][lane] = u_pair;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0 && lane < 8) {
        int row = g * 8 + lane;
        if (row < out_rows) {
            float gv = slm_g[0][lane] + slm_g[1][lane] + slm_g[2][lane] + slm_g[3][lane];
            float uv = slm_u[0][lane] + slm_u[1][lane] + slm_u[2][lane] + slm_u[3][lane];
            float act = (gv / (1.0f + exp(-gv))) * uv;
            h_out[(size_t)k * ldy + row] = (half)act;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_q4_1_f16_grouped_gu_silu(
    __global const uchar *g_wqs_base, __global const half *g_wd_base,
    __global const uchar *u_wqs_base, __global const half *u_wd_base,
    __global half *h_out,
    __global const half * restrict x_f16,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ldy, int nb)
{
    const int g = (int)get_group_id(0);
    const int k = (int)get_group_id(1);
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    const int r = lane & 7, c_off = lane >> 3;

    __local float slm_g[4][8];
    __local float slm_u[4][8];

    __global const uint *g_wp = (__global const uint *)(g_wqs_base + (size_t)k * (size_t)wqs_stride + (size_t)g * nb * 128);
    __global const half *g_dp = g_wd_base + (size_t)k * (size_t)wd_stride + (size_t)g * nb * 16;
    __global const uint *u_wp = (__global const uint *)(u_wqs_base + (size_t)k * (size_t)wqs_stride + (size_t)g * nb * 128);
    __global const half *u_dp = u_wd_base + (size_t)k * (size_t)wd_stride + (size_t)g * nb * 16;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = sg_id; b < nb; b += 4) {
        __global const half *xb = x_f16 + (size_t)b * 32;
        half4 x_lo0 = vload4(0, xb + c_off * 4);
        half4 x_hi0 = vload4(0, xb + 16 + c_off * 4);
        half4 x_lo1 = vload4(0, xb + 8 + c_off * 4);
        half4 x_hi1 = vload4(0, xb + 24 + c_off * 4);

        float sx = (float)x_lo0.s0 + (float)x_lo0.s1 + (float)x_lo0.s2 + (float)x_lo0.s3
                 + (float)x_hi0.s0 + (float)x_hi0.s1 + (float)x_hi0.s2 + (float)x_hi0.s3
                 + (float)x_lo1.s0 + (float)x_lo1.s1 + (float)x_lo1.s2 + (float)x_lo1.s3
                 + (float)x_hi1.s0 + (float)x_hi1.s1 + (float)x_hi1.s2 + (float)x_hi1.s3;

        uint gq0 = g_wp[(size_t)b * 32 + lane];
        uint gq1 = g_wp[(size_t)b * 32 + 16 + lane];
        uint uq0 = u_wp[(size_t)b * 32 + lane];
        uint uq1 = u_wp[(size_t)b * 32 + 16 + lane];

        float gs = gemv_q4_1_chunk_dot(gq0, x_lo0, x_hi0) + gemv_q4_1_chunk_dot(gq1, x_lo1, x_hi1);
        float us = gemv_q4_1_chunk_dot(uq0, x_lo0, x_hi0) + gemv_q4_1_chunk_dot(uq1, x_lo1, x_hi1);

        float gd = (float)g_dp[(size_t)b * 16 + r];
        float gm = (float)g_dp[(size_t)b * 16 + 8 + r];
        float ud = (float)u_dp[(size_t)b * 16 + r];
        float um = (float)u_dp[(size_t)b * 16 + 8 + r];

        acc_g = fma(gd, gs, fma(gm, sx, acc_g));
        acc_u = fma(ud, us, fma(um, sx, acc_u));
    }

    float g_pair = acc_g + intel_sub_group_shuffle_down(acc_g, acc_g, 8);
    float u_pair = acc_u + intel_sub_group_shuffle_down(acc_u, acc_u, 8);
    if (lane < 8) {
        slm_g[sg_id][lane] = g_pair;
        slm_u[sg_id][lane] = u_pair;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0 && lane < 8) {
        int row = g * 8 + lane;
        if (row < out_rows) {
            float gv = slm_g[0][lane] + slm_g[1][lane] + slm_g[2][lane] + slm_g[3][lane];
            float uv = slm_u[0][lane] + slm_u[1][lane] + slm_u[2][lane] + slm_u[3][lane];
            float act = (gv / (1.0f + exp(-gv))) * uv;
            h_out[(size_t)k * ldy + row] = (half)act;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_iq4_nl_f16_grouped_down_acc(
    __global const uchar *d_wqs_base, __global const half *d_wd_base,
    __global float *out,
    __global const half * restrict h_in,
    __global const float * restrict weights,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ld_in, int nb, int n_exp_used)
{
    const int g = (int)get_group_id(0);
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    const int lid = sg_id * 16 + lane;
    const int r = lane & 7, c_off = lane >> 3;

    __local half slm_lut[16];
    __local float slm_d[4][8];
    gemv_init_iq4_lut(lid, slm_lut);

    float total_acc = 0.0f;
    for (int k = 0; k < n_exp_used; k++) {
        __global const uint *wp = (__global const uint *)(d_wqs_base + (size_t)k * (size_t)wqs_stride + (size_t)g * nb * 128);
        __global const half *dp = d_wd_base + (size_t)k * (size_t)wd_stride + (size_t)g * nb * 8;
        __global const half *xk = h_in + (size_t)k * ld_in;

        float acc = 0.0f;
        for (int b = sg_id; b < nb; b += 4) {
            __global const half *xb = xk + (size_t)b * 32;
            half4 x_lo0 = vload4(0, xb + c_off * 4);
            half4 x_hi0 = vload4(0, xb + 16 + c_off * 4);
            half4 x_lo1 = vload4(0, xb + 8 + c_off * 4);
            half4 x_hi1 = vload4(0, xb + 24 + c_off * 4);

            uint q0 = wp[(size_t)b * 32 + lane];
            uint q1 = wp[(size_t)b * 32 + 16 + lane];
            float s = gemv_iq4_nl_chunk_dot(q0, x_lo0, x_hi0, slm_lut)
                    + gemv_iq4_nl_chunk_dot(q1, x_lo1, x_hi1, slm_lut);
            acc = fma((float)dp[(size_t)b * 8 + r], s, acc);
        }

        float pair = acc + intel_sub_group_shuffle_down(acc, acc, 8);
        if (lane < 8) slm_d[sg_id][lane] = pair;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_id == 0 && lane < 8) {
            float ev = slm_d[0][lane] + slm_d[1][lane] + slm_d[2][lane] + slm_d[3][lane];
            total_acc = fma(weights[k], ev, total_acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg_id == 0 && lane < 8) {
        int row = g * 8 + lane;
        if (row < out_rows) out[row] = total_acc;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_q4_1_f16_grouped_down_acc(
    __global const uchar *d_wqs_base, __global const half *d_wd_base,
    __global float *out,
    __global const half * restrict h_in,
    __global const float * restrict weights,
    ulong wqs_stride, ulong wd_stride,
    int out_rows, int ld_in, int nb, int n_exp_used)
{
    const int g = (int)get_group_id(0);
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    const int r = lane & 7, c_off = lane >> 3;

    __local float slm_d[4][8];

    float total_acc = 0.0f;
    for (int k = 0; k < n_exp_used; k++) {
        __global const uint *wp = (__global const uint *)(d_wqs_base + (size_t)k * (size_t)wqs_stride + (size_t)g * nb * 128);
        __global const half *dp = d_wd_base + (size_t)k * (size_t)wd_stride + (size_t)g * nb * 16;
        __global const half *xk = h_in + (size_t)k * ld_in;

        float acc = 0.0f;
        for (int b = sg_id; b < nb; b += 4) {
            __global const half *xb = xk + (size_t)b * 32;
            half4 x_lo0 = vload4(0, xb + c_off * 4);
            half4 x_hi0 = vload4(0, xb + 16 + c_off * 4);
            half4 x_lo1 = vload4(0, xb + 8 + c_off * 4);
            half4 x_hi1 = vload4(0, xb + 24 + c_off * 4);

            float sx = (float)x_lo0.s0 + (float)x_lo0.s1 + (float)x_lo0.s2 + (float)x_lo0.s3
                     + (float)x_hi0.s0 + (float)x_hi0.s1 + (float)x_hi0.s2 + (float)x_hi0.s3
                     + (float)x_lo1.s0 + (float)x_lo1.s1 + (float)x_lo1.s2 + (float)x_lo1.s3
                     + (float)x_hi1.s0 + (float)x_hi1.s1 + (float)x_hi1.s2 + (float)x_hi1.s3;

            uint q0 = wp[(size_t)b * 32 + lane];
            uint q1 = wp[(size_t)b * 32 + 16 + lane];
            float s = gemv_q4_1_chunk_dot(q0, x_lo0, x_hi0) + gemv_q4_1_chunk_dot(q1, x_lo1, x_hi1);
            float d = (float)dp[(size_t)b * 16 + r];
            float m = (float)dp[(size_t)b * 16 + 8 + r];
            acc = fma(d, s, fma(m, sx, acc));
        }

        float pair = acc + intel_sub_group_shuffle_down(acc, acc, 8);
        if (lane < 8) slm_d[sg_id][lane] = pair;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_id == 0 && lane < 8) {
            float ev = slm_d[0][lane] + slm_d[1][lane] + slm_d[2][lane] + slm_d[3][lane];
            total_acc = fma(weights[k], ev, total_acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg_id == 0 && lane < 8) {
        int row = g * 8 + lane;
        if (row < out_rows) out[row] = total_acc;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_iq4_nl_f16(
    __global const uchar *wqs, __global const half *wd,
    __global float *out,
    __global const half * restrict x_f16,
    int out_rows, int nb)
{
    const int g = (int)get_group_id(0);
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    const int lid = sg_id * 16 + lane;
    const int r = lane & 7, c_off = lane >> 3;

    __local half slm_lut[16];
    __local float slm_out[4][8];
    gemv_init_iq4_lut(lid, slm_lut);

    __global const uint *wp = (__global const uint *)(wqs + (size_t)g * nb * 128);
    __global const half *dp = wd + (size_t)g * nb * 8;

    float acc = 0.0f;
    for (int b = sg_id; b < nb; b += 4) {
        __global const half *xb = x_f16 + (size_t)b * 32;
        half4 x_lo0 = vload4(0, xb + c_off * 4);
        half4 x_hi0 = vload4(0, xb + 16 + c_off * 4);
        half4 x_lo1 = vload4(0, xb + 8 + c_off * 4);
        half4 x_hi1 = vload4(0, xb + 24 + c_off * 4);

        uint q0 = wp[(size_t)b * 32 + lane];
        uint q1 = wp[(size_t)b * 32 + 16 + lane];
        float s = gemv_iq4_nl_chunk_dot(q0, x_lo0, x_hi0, slm_lut)
                + gemv_iq4_nl_chunk_dot(q1, x_lo1, x_hi1, slm_lut);
        acc = fma((float)dp[(size_t)b * 8 + r], s, acc);
    }

    float pair = acc + intel_sub_group_shuffle_down(acc, acc, 8);
    if (lane < 8) slm_out[sg_id][lane] = pair;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0 && lane < 8) {
        int row = g * 8 + lane;
        if (row < out_rows)
            out[row] = slm_out[0][lane] + slm_out[1][lane] + slm_out[2][lane] + slm_out[3][lane];
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_q4_1_f16(
    __global const uchar *wqs, __global const half *wd,
    __global float *out,
    __global const half * restrict x_f16,
    int out_rows, int nb)
{
    const int g = (int)get_group_id(0);
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    const int r = lane & 7, c_off = lane >> 3;

    __local float slm_out[4][8];

    __global const uint *wp = (__global const uint *)(wqs + (size_t)g * nb * 128);
    __global const half *dp = wd + (size_t)g * nb * 16;

    float acc = 0.0f;
    for (int b = sg_id; b < nb; b += 4) {
        __global const half *xb = x_f16 + (size_t)b * 32;
        half4 x_lo0 = vload4(0, xb + c_off * 4);
        half4 x_hi0 = vload4(0, xb + 16 + c_off * 4);
        half4 x_lo1 = vload4(0, xb + 8 + c_off * 4);
        half4 x_hi1 = vload4(0, xb + 24 + c_off * 4);

        float sx = (float)x_lo0.s0 + (float)x_lo0.s1 + (float)x_lo0.s2 + (float)x_lo0.s3
                 + (float)x_hi0.s0 + (float)x_hi0.s1 + (float)x_hi0.s2 + (float)x_hi0.s3
                 + (float)x_lo1.s0 + (float)x_lo1.s1 + (float)x_lo1.s2 + (float)x_lo1.s3
                 + (float)x_hi1.s0 + (float)x_hi1.s1 + (float)x_hi1.s2 + (float)x_hi1.s3;

        uint q0 = wp[(size_t)b * 32 + lane];
        uint q1 = wp[(size_t)b * 32 + 16 + lane];
        float s = gemv_q4_1_chunk_dot(q0, x_lo0, x_hi0) + gemv_q4_1_chunk_dot(q1, x_lo1, x_hi1);
        float d = (float)dp[(size_t)b * 16 + r];
        float m = (float)dp[(size_t)b * 16 + 8 + r];
        acc = fma(d, s, fma(m, sx, acc));
    }

    float pair = acc + intel_sub_group_shuffle_down(acc, acc, 8);
    if (lane < 8) slm_out[sg_id][lane] = pair;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0 && lane < 8) {
        int row = g * 8 + lane;
        if (row < out_rows)
            out[row] = slm_out[0][lane] + slm_out[1][lane] + slm_out[2][lane] + slm_out[3][lane];
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_q8_0_f16_gu_silu(
    __global const uchar *g_wqs, __global const half *g_wd,
    __global const uchar *u_wqs, __global const half *u_wd,
    __global half *h_out,
    __global const half * restrict x_f16,
    int out_rows, int nb)
{
    const int g = (int)get_group_id(0);
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    const int r = lane & 7, c_off = lane >> 3;

    __local float slm_g[4][8];
    __local float slm_u[4][8];

    __global const int *g_wp = (__global const int *)(g_wqs + (size_t)g * nb * 256);
    __global const half *g_dp = g_wd + (size_t)g * nb * 8;
    __global const int *u_wp = (__global const int *)(u_wqs + (size_t)g * nb * 256);
    __global const half *u_dp = u_wd + (size_t)g * nb * 8;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = sg_id; b < nb; b += 4) {
        __global const half *xb = x_f16 + (size_t)b * 32;
        float gs = 0.0f, us = 0.0f;
        for (int cb = 0; cb < 8; cb += 2) {
            half4 xv = vload4(0, xb + (cb + c_off) * 4);
            int gq = g_wp[(size_t)b * 64 + cb * 8 + lane];
            int uq = u_wp[(size_t)b * 64 + cb * 8 + lane];
            gs += gemv_q8_0_chunk_dot(gq, xv);
            us += gemv_q8_0_chunk_dot(uq, xv);
        }
        acc_g = fma((float)g_dp[(size_t)b * 8 + r], gs, acc_g);
        acc_u = fma((float)u_dp[(size_t)b * 8 + r], us, acc_u);
    }

    float g_pair = acc_g + intel_sub_group_shuffle_down(acc_g, acc_g, 8);
    float u_pair = acc_u + intel_sub_group_shuffle_down(acc_u, acc_u, 8);
    if (lane < 8) {
        slm_g[sg_id][lane] = g_pair;
        slm_u[sg_id][lane] = u_pair;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0 && lane < 8) {
        int row = g * 8 + lane;
        if (row < out_rows) {
            float gv = slm_g[0][lane] + slm_g[1][lane] + slm_g[2][lane] + slm_g[3][lane];
            float uv = slm_u[0][lane] + slm_u[1][lane] + slm_u[2][lane] + slm_u[3][lane];
            float act = (gv / (1.0f + exp(-gv))) * uv;
            h_out[row] = (half)act;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_q8_0_f16(
    __global const uchar *wqs, __global const half *wd,
    __global float *out,
    __global const half * restrict x_f16,
    int out_rows, int nb)
{
    const int g = (int)get_group_id(0);
    const int sg_id = get_sub_group_id(), lane = get_sub_group_local_id();
    const int r = lane & 7, c_off = lane >> 3;

    __local float slm_out[4][8];

    __global const int *wp = (__global const int *)(wqs + (size_t)g * nb * 256);
    __global const half *dp = wd + (size_t)g * nb * 8;

    float acc = 0.0f;
    for (int b = sg_id; b < nb; b += 4) {
        __global const half *xb = x_f16 + (size_t)b * 32;
        float s = 0.0f;
        for (int cb = 0; cb < 8; cb += 2) {
            half4 xv = vload4(0, xb + (cb + c_off) * 4);
            int q = wp[(size_t)b * 64 + cb * 8 + lane];
            s += gemv_q8_0_chunk_dot(q, xv);
        }
        acc = fma((float)dp[(size_t)b * 8 + r], s, acc);
    }

    float pair = acc + intel_sub_group_shuffle_down(acc, acc, 8);
    if (lane < 8) slm_out[sg_id][lane] = pair;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0 && lane < 8) {
        int row = g * 8 + lane;
        if (row < out_rows)
            out[row] = slm_out[0][lane] + slm_out[1][lane] + slm_out[2][lane] + slm_out[3][lane];
    }
}
