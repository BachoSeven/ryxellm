/* Inkling-2 OpenCL kernels. */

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
