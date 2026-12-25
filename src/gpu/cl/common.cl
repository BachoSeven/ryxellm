/* Shared OpenCL C types, unpacking, activation, and quantization helpers. */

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

static inline float reduce_wg_sum128(float v, int sg_id, int lane, __local float *slm_sum) {
    float sg_s = sub_group_reduce_add(v);
    if (lane == 0) slm_sum[sg_id] = sg_s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_id == 0) {
        float tot = sub_group_reduce_add(lane < 8 ? slm_sum[lane] : 0.0f);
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


static inline int dot_s8x16(uint4 w, uint4 a) {
    return dot_4x8packed_ss_int(w.s0, a.s0) + dot_4x8packed_ss_int(w.s1, a.s1)
         + dot_4x8packed_ss_int(w.s2, a.s2) + dot_4x8packed_ss_int(w.s3, a.s3);
}

/* Reuse the CPU's eight-row layout and Q8 activations. Each lane owns a
 * complete output row and accumulates its low and high halves in CPU order. */

static inline int8 unpack_bf16x16_to_f16_b(__global const ushort *wr) {
    ushort8 u0 = vload8(0, wr);
    ushort8 u1 = vload8(0, wr + 8);
    half8 h0 = convert_half8(as_float8(convert_uint8(u0) << 16));
    half8 h1 = convert_half8(as_float8(convert_uint8(u1) << 16));
    return (int8)(as_int4(h0), as_int4(h1));
}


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

/* Register-first subgroup-16 (8 subgroups x 16 lanes x 8 elems = 1024)
 * Walsh-Hadamard 1024 + Q8_128 quantization helper.
 * Requires local_size = 128 (8 subgroups of 16) and __local float smem[1024].
 * Writes 8 contiguous block_q8_128 (8 * 132 = 1056 bytes) at dst_blk. */
inline void had1024_sg16_q8_128(float8 v, __local float *smem, int sg_id, int lane,
                                __global uchar * restrict dst_blk) {
    /* Intra-lane FWHT: span = 1, 2, 4 */
    float8 p1 = (float8)(v.s0 + v.s1, v.s0 - v.s1, v.s2 + v.s3, v.s2 - v.s3,
                         v.s4 + v.s5, v.s4 - v.s5, v.s6 + v.s7, v.s6 - v.s7);
    float8 p2 = (float8)(p1.s0 + p1.s2, p1.s1 + p1.s3, p1.s0 - p1.s2, p1.s1 - p1.s3,
                         p1.s4 + p1.s6, p1.s5 + p1.s7, p1.s4 - p1.s6, p1.s5 - p1.s7);
    v = (float8)(p2.s0 + p2.s4, p2.s1 + p2.s5, p2.s2 + p2.s6, p2.s3 + p2.s7,
                 p2.s0 - p2.s4, p2.s1 - p2.s5, p2.s2 - p2.s6, p2.s3 - p2.s7);
    /* Intra-subgroup FWHT: span = 8, 16, 32, 64 */
    for (int mask = 1; mask <= 8; mask <<= 1) {
        float8 partner = intel_sub_group_shuffle_xor(v, mask);
        v = (lane & mask) ? (partner - v) : (v + partner);
    }
    /* Single SLM exchange for cross-chunk FWHT: span = 128, 256, 512 */
    const int lane_off = lane * 8;
    vstore8(v, 0, smem + sg_id * 128 + lane_off);
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 acc = (float8)0.0f;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        int m = sg_id & c;
        int parity = (m ^ (m >> 1) ^ (m >> 2)) & 1;
        float8 xc = vload8(0, smem + c * 128 + lane_off);
        acc += parity ? -xc : xc;
    }
    acc *= 0.03125f; /* rsqrt(1024.0f) = 1.0f / 32.0f */
    float lmax = fmax(fmax(fmax(fabs(acc.s0), fabs(acc.s1)), fmax(fabs(acc.s2), fabs(acc.s3))),
                      fmax(fmax(fabs(acc.s4), fabs(acc.s5)), fmax(fabs(acc.s6), fabs(acc.s7))));
    float d = sub_group_reduce_max(lmax) / 127.0f;
    float id = d != 0.0f ? (1.0f / d) : 0.0f;
    char8 cq = convert_char8_rte(acc * id);
    __global uchar *dp = dst_blk + (size_t)sg_id * 132;
    vstore2(as_uint2(cq), lane, (__global uint *)(dp + 4));
    if (lane == 0) *(__global float *)dp = d;
}

