/* Gated DeltaNet (GDN) OpenCL kernels. */

/* Compute GDN decay = exp(softplus(alpha_w * act + ssm_dt) * ssm_a) and beta = sigmoid(beta_w * act).
 * Group: 64 threads (8 subgroups x 8 lanes). Grid: (H_v, n_tok, 1). */
#define DEF_GDN_PREP_ALPHA_BETA(KNAME, ACT_T, LOAD_X8, EXP_FN, RECIP_FN) \
__attribute__((intel_reqd_sub_group_size(8))) \
__kernel void KNAME( \
    __global const ACT_T * restrict act, int ld_act, \
    __global const float * restrict alpha_w, \
    __global const float * restrict beta_w, \
    __global const float * restrict ssm_dt, \
    __global const float * restrict ssm_a, \
    __global float * restrict decay_out, \
    __global float * restrict beta_out, \
    int n_tok, int E, int H_v) \
{ \
    __local float sa[8], sb[8]; \
    const int hv = (int)get_group_id(0); \
    const int t  = (int)get_group_id(1); \
    const int sg = get_sub_group_id(); \
    const int lane = get_sub_group_local_id(); \
    const int lid = sg * 8 + lane; \
    if (hv >= H_v || t >= n_tok) return; \
    __global const ACT_T *xt = act + (size_t)t * ld_act; \
    __global const float *aw = alpha_w + (size_t)hv * E; \
    __global const float *bw = beta_w  + (size_t)hv * E; \
    float acc_a = 0.0f, acc_b = 0.0f; \
    for (int i = lid * 8; i < E; i += 512) { \
        float8 xv = LOAD_X8(xt + i); \
        float8 a8 = vload8(0, aw + i) * xv; \
        float8 b8 = vload8(0, bw + i) * xv; \
        acc_a += a8.s0 + a8.s1 + a8.s2 + a8.s3 + a8.s4 + a8.s5 + a8.s6 + a8.s7; \
        acc_b += b8.s0 + b8.s1 + b8.s2 + b8.s3 + b8.s4 + b8.s5 + b8.s6 + b8.s7; \
    } \
    float sg_a = sub_group_reduce_add(acc_a); \
    float sg_b = sub_group_reduce_add(acc_b); \
    if (lane == 0) { sa[sg] = sg_a; sb[sg] = sg_b; } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg == 0) { \
        float ta = sub_group_reduce_add(sa[lane]); \
        float tb = sub_group_reduce_add(sb[lane]); \
        if (lane == 0) { \
            float ab = ta + ssm_dt[hv]; \
            float sp = ab > 20.0f ? ab : log1p(EXP_FN(ab)); \
            decay_out[(size_t)t * H_v + hv] = EXP_FN(sp * ssm_a[hv]); \
            beta_out [(size_t)t * H_v + hv] = RECIP_FN(1.0f + EXP_FN(-tb)); \
        } \
    } \
}
#define GDN_LOAD_F16(p) convert_float8(vload8(0, (p)))
#define GDN_LOAD_F32(p) vload8(0, (p))
#define GDN_RECIP_F32(x) (1.0f / (x))
DEF_GDN_PREP_ALPHA_BETA(gdn_prep_alpha_beta, half, GDN_LOAD_F16, native_exp, native_recip)
DEF_GDN_PREP_ALPHA_BETA(gdn_prep_alpha_beta_f32, float, GDN_LOAD_F32, exp, GDN_RECIP_F32)
#undef GDN_LOAD_F16
#undef GDN_LOAD_F32
#undef GDN_RECIP_F32
#undef DEF_GDN_PREP_ALPHA_BETA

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

/* Fused GDN per-head RMSNorm * SiLU(gate) + grouped head permutation + Hadamard1024 + Q8_128.
 * S must be 128, H_v % 8 == 0 (8 heads = 1024 elements per WG).
 * local_size = 128 (8 subgroups of 16, 1 head per subgroup), 1 SLM barrier. */
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gdn_norm_gate_had1024_q8(
    __global const float * restrict o, int ld_o,
    __global const float * restrict z, int ld_z,
    __global const float * restrict nw,
    __global uchar * restrict dst_qa, int qstride_bytes,
    __global const char * restrict sign,
    int n_tok, int H_v, int nk, int rep, float eps)
{
    __local float smem[1024];
    const int blk_idx = (int)get_group_id(0);
    const int t       = (int)get_group_id(1);
    if (t >= n_tok) return;
    const int sg_id   = get_sub_group_id();
    const int lane    = get_sub_group_local_id();
    const int hv_out  = blk_idx * 8 + sg_id;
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
    had1024_sg16_q8_128(res, smem, sg_id, lane, dst_qa + (size_t)t * qstride_bytes + (size_t)blk_idx * 1056);
}
