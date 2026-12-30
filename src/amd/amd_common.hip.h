/* AMD iGPU backends: what the engines share. Included after the geometry constants of the model:
 *   S = delta-net state size, HK, HV = its key and value heads, DI = HV * S, CC = (2 * HK + HV) * S channels of the
 *   convolution, KC = its width, RS = row of recurrent inputs; H, HKV = attention and key heads, D = head size,
 *   RD2 = rotary pairs; AMD_MAX_PEND = most tokens of a small batch. */
#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/mman.h>
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

/* ---- assembly text, built at compile time ---- */
struct Txt {
    char s[260000]{}; size_t n = 0;
    constexpr void c(char x) { s[n++] = x; }
    constexpr Txt &operator<<(const char *p) { while (*p) c(*p++); return *this; }
    constexpr Txt &operator<<(int v) {
        if (v < 0) { c('-'); v = -v; }
        char b[12]{}; int k = 0;
        do { b[k++] = char('0' + v % 10); v /= 10; } while (v);
        while (k) c(b[--k]);
        return *this;
    }
    constexpr const char *data() const { return s; }
    constexpr size_t size() const { return n; }
};
struct Reg { char s[16]{}; size_t n = 0; constexpr const char *data() const { return s; } constexpr size_t size() const { return n; } };
constexpr Reg mkreg(const char *pre, int a, int b = -1) {
    Txt t; t << pre;
    if (b >= 0) t << "{v[" << a << ":" << b << "]}"; else if (*pre == '=') t << "{v" << a << "}"; else t << a;
    Reg r; for (size_t i = 0; i < t.n; i++) r.s[i] = t.s[i];
    r.n = t.n; return r;
}

/* s32 is the unused stack pointer: reserved, so it never holds a live value and must not be listed */
#define S10(d) "s" #d "0", "s" #d "1", "s" #d "2", "s" #d "3", "s" #d "4", "s" #d "5", "s" #d "6", "s" #d "7", "s" #d "8", "s" #d "9"
#define CLOB_SBANKS "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", S10(1), S10(2), "s30", "s31", "s33", "s34", "s35", "s36", "s37", "s38", "s39", S10(4), S10(5), S10(6), S10(7), S10(8), "s90", "s91", "s92", "s93", "s94", "s95"

/* Gated delta net, one head: 64 of its 128 state rows in the lanes, the row in 128 VGPRs, q and k broadcast.
 *   d = (v - dec * M k) * beta;  M = dec * M + d k;  out = M q
 * M k for the next token is accumulated while M is updated, so every token is one sweep over the state.
 * Runs n1 pending tokens, stores the state if asked, runs n2 tokens, stores the state if asked.
 * Reads up to two rows past the last one. s[96:97] = row + 512*k_head, s98 = offset of {dec, beta} */
struct Rec {
    static constexpr int M = 8, MK = 136, OUT = 138, DJ = 140, V = 141, NV = 142, RB = RS * 4, KO = HK * S * 4;
    struct Gen {
        Txt o; int lab = 0;
        constexpr void line(int r, int off) { o << "s_load_b512 s[" << r << ":" << r + 15 << "], s[96:97], " << off << "\n"; }
        constexpr void bank(int g, int tok) { int b = (g & 1) * 48; line(b, tok * RB + g * 64); line(b + 16, tok * RB + KO + g * 64); line(b + 32, (tok + 1) * RB + KO + g * 64); }
        constexpr void state(bool store) {
            for (int i = 0; i < 128; i += 4)
                if (store) o << "global_store_b128 v[2:3], v[" << M + i << ":" << M + i + 3 << "], off offset:" << i * 4 << "\n";
                else o << "global_load_b128 v[" << M + i << ":" << M + i + 3 << "], v[2:3], off offset:" << i * 4 << "\n";
        }
        constexpr void tokens(int cnt) {         /* loop over v_readfirstlane(v[cnt]) tokens */
            int L = lab++;
            o << "v_readfirstlane_b32 s99, v" << cnt << "\ns_cmp_eq_i32 s99, 0\ns_cbranch_scc1 .Lrece" << L << "%=\n.p2align 6\n.Lrec" << L << "%=:\ns_waitcnt vmcnt(0) lgkmcnt(0)\n";
            o << "v_fma_f32 v" << DJ << ", -s100, v" << MK << ", v" << V << "\nv_mul_f32_e32 v" << DJ << ", s101, v" << DJ << "\n";
            o << "s_load_b64 s[102:103], s[96:97], s98 offset:" << RB << "\nglobal_load_b32 v" << V << ", v1, s[96:97]\n";
            for (int i = 0; i < 4; i++) o << "v_mov_b32_e32 v" << MK + i << ", 0\n";
            for (int g = 0; g < 8; g++) {
                int b = (g & 1) * 48, m = M + g * 16;
                if (g) o << "s_waitcnt lgkmcnt(0)\n";
                if (g < 7) bank(g + 1, 0); else bank(0, 1);
                for (int i = 0; i < 16; i++) o << "v_mul_f32_e32 v" << m + i << ", s100, v" << m + i << "\n";
                for (int i = 0; i < 16; i++) o << "v_fmac_f32_e32 v" << m + i << ", s" << b + 16 + i << ", v" << DJ << "\n";
                for (int i = 0; i < 16; i++) o << "v_fmac_f32_e32 v" << OUT + (i & 1) << ", s" << b + i << ", v" << m + i << "\nv_fmac_f32_e32 v" << MK + (i & 1) << ", s" << b + 32 + i << ", v" << m + i << "\n";
            }
            o << "v_add_f32_e32 v" << OUT << ", v" << OUT << ", v" << OUT + 1 << "\nv_add_f32_e32 v" << MK << ", v" << MK << ", v" << MK + 1 << "\n";
            o << "global_store_b32 v6, v" << OUT << ", s[104:105]\ns_add_u32 s104, s104, " << DI * 4 << "\ns_addc_u32 s105, s105, 0\n";
            o << "s_mov_b64 s[100:101], s[102:103]\ns_add_u32 s96, s96, " << RB << "\ns_addc_u32 s97, s97, 0\n";
            o << "s_add_i32 s99, s99, -1\ns_cmp_lg_i32 s99, 0\ns_cbranch_scc1 .Lrec" << L << "%=\n.Lrece" << L << "%=:\n";
        }
        constexpr void commit(int flag) {
            int L = lab++;
            o << "v_readfirstlane_b32 s99, v" << flag << "\ns_cmp_eq_i32 s99, 0\ns_cbranch_scc1 .Lrecc" << L << "%=\n"; state(true); o << ".Lrecc" << L << "%=:\n";
        }
    };
    /* v0 = offset of v[token 0], v1 = same for the next token, v[2:3] = state row, v4, v5 = n1, n2, v6 = output offset, v7 = commit bits */
    static constexpr Txt make() {
        Gen g; Txt &o = g.o;
        g.state(false);
        o << "s_load_b64 s[100:101], s[96:97], s98\nglobal_load_b32 v" << V << ", v0, s[96:97]\n";
        for (int i = 0; i < 6; i++) g.line(i * 16, KO + i * 64);
        o << "s_waitcnt vmcnt(0) lgkmcnt(0)\nv_mov_b32_e32 v" << MK << ", 0\nv_mov_b32_e32 v" << MK + 1 << ", 0\n";
        for (int i = 0; i < 96; i++) o << "v_fmac_f32_e32 v" << MK + (i & 1) << ", s" << i << ", v" << M + i << "\n";
        g.line(0, KO + 6 * 64); g.line(16, KO + 7 * 64);
        o << "s_waitcnt lgkmcnt(0)\n";
        for (int i = 0; i < 32; i++) o << "v_fmac_f32_e32 v" << MK + (i & 1) << ", s" << i << ", v" << M + 96 + i << "\n";
        o << "v_add_f32_e32 v" << MK << ", v" << MK << ", v" << MK + 1 << "\n";
        g.bank(0, 0);
        g.tokens(4);
        o << "v_and_b32_e32 v0, 1, v7\n"; g.commit(0);
        g.tokens(5);
        o << "v_and_b32_e32 v0, 2, v7\n"; g.commit(0);
        o << "s_waitcnt vmcnt(0) lgkmcnt(0)\n";
        return o;
    }
};
inline constexpr Txt REC_ASM = Rec::make();
template <int V> inline constexpr Reg REC_CLB = mkreg("v", V < Rec::NV ? V : 8);
#define R10(d) (REC_CLB<d##0>), (REC_CLB<d##1>), (REC_CLB<d##2>), (REC_CLB<d##3>), (REC_CLB<d##4>), (REC_CLB<d##5>), (REC_CLB<d##6>), (REC_CLB<d##7>), (REC_CLB<d##8>), (REC_CLB<d##9>)

/* ---- device helpers ---- */
#define DEV __device__ __forceinline__
#define KERNEL(wg) __global__ __attribute__((amdgpu_flat_work_group_size(wg, wg)))
typedef _Float16 half;
typedef float f4 __attribute__((ext_vector_type(4)));
typedef f4 f4u __attribute__((aligned(4)));
typedef uint32_t u4 __attribute__((ext_vector_type(4)));
typedef u4 u4u __attribute__((aligned(4)));
typedef uint32_t u2 __attribute__((ext_vector_type(2)));
typedef u2 u2u __attribute__((aligned(4)));
typedef uint32_t u16x __attribute__((ext_vector_type(16)));
typedef half h2 __attribute__((ext_vector_type(2)));
#define SCALAR_MEM __attribute__((address_space(4)))   /* constant memory: loads go to scalar registers */

template <class V> DEV unsigned lds(V &v) { return (unsigned)(uintptr_t)(__attribute__((address_space(3))) char *)(char *)&v; }   /* address in local memory */
template <class A, class B> DEV A as(B x) { return __builtin_bit_cast(A, x); }
/* value held by lane ^ X */
template <int X> DEV uint32_t xl(uint32_t v) {
    if constexpr (X < 16) return __builtin_amdgcn_update_dpp(v, v, 0x160 | X, 0xf, 0xf, 1);
    else if constexpr (X == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, 1, 0);
    else return __builtin_amdgcn_permlane64(v);
}
template <int X> DEV float xl(float v) { return as<float>(xl<X>(as<uint32_t>(v))); }
template <int X> DEV int xl(int v) { return (int)xl<X>((uint32_t)v); }
DEV float wsum(float v) { v += xl<1>(v); v += xl<2>(v); v += xl<4>(v); v += xl<8>(v); v += xl<16>(v); return v + xl<32>(v); }
DEV float wmax(float v) { v = fmaxf(v, xl<1>(v)); v = fmaxf(v, xl<2>(v)); v = fmaxf(v, xl<4>(v)); v = fmaxf(v, xl<8>(v)); v = fmaxf(v, xl<16>(v)); return fmaxf(v, xl<32>(v)); }
DEV void ld16(const float *p, float (&v)[16]) {
#pragma unroll
    for (int i = 0; i < 4; i++) { f4 q = *(const f4u *)(p + i * 4); v[i * 4] = q.x; v[i * 4 + 1] = q.y; v[i * 4 + 2] = q.z; v[i * 4 + 3] = q.w; }
}
DEV void st16(float *p, const float (&v)[16]) {
#pragma unroll
    for (int i = 0; i < 4; i++) *(f4u *)(p + i * 4) = f4{ v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3] };
}
DEV float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
DEV float silu(float x) { return x * sigmoid(x); }

/* normalized Walsh-Hadamard transform of blocks of N = 256, 512 or 1024 values, 16 consecutive ones per lane */
template <int X> DEV void butterfly(float (&v)[16], int lane) {
    const float s = (lane & X) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = fmaf(s, v[i], xl<X>(v[i]));
}
template <int N> DEV void had(float (&v)[16], int lane) {
#pragma unroll
    for (int h = 1; h < 16; h *= 2)
#pragma unroll
        for (int i = 0; i < 16; i += 2 * h)
#pragma unroll
            for (int j = i; j < i + h; j++) { float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
    butterfly<1>(v, lane); butterfly<2>(v, lane); butterfly<4>(v, lane); butterfly<8>(v, lane);
    if constexpr (N >= 512) butterfly<16>(v, lane);
    if constexpr (N >= 1024) butterfly<32>(v, lane);
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] *= N == 1024 ? 0.03125f : N == 512 ? 0.044194173824159216f : 0.0625f;
}
DEV void flip(float (&v)[16], uint32_t bits) {   /* bit j set: negate value j */
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = as<float>(as<uint32_t>(v[i]) ^ ((bits << (31 - i)) & 0x80000000u));
}

/* ---- kernels ---- */
/* causal convolution over tokens, SiLU, and unit-length q and k (q also gets the 1/sqrt(S) output scale) */
KERNEL(64) void k_conv(const float *win, const float *in, float *out, float *tail, const float *w, float eps, int N) {
    const int g = blockIdx.x, lane = threadIdx.x, ch = g * S + lane * 2;
    const f4 w0 = *(const f4u *)(w + ch * KC), w1 = *(const f4u *)(w + ch * KC + 4);
    float a0 = win[ch], a1 = win[ch + 1], b0 = win[CC + ch], b1 = win[CC + ch + 1], c0 = win[2 * CC + ch], c1 = win[2 * CC + ch + 1];
    for (int t = 0; t < N; t++) {
        const float d0 = in[(size_t)t * CC + ch], d1 = in[(size_t)t * CC + ch + 1];
        float y0 = silu(w0.x * a0 + w0.y * b0 + w0.z * c0 + w0.w * d0), y1 = silu(w1.x * a1 + w1.y * b1 + w1.z * c1 + w1.w * d1);
        if (g < 2 * HK) { const float k = (g < HK ? 0.08838834764831845f : 1.0f) / sqrtf(wsum(y0 * y0 + y1 * y1) + eps); y0 *= k; y1 *= k; }
        out[(size_t)t * RS + ch] = y0; out[(size_t)t * RS + ch + 1] = y1;
        a0 = b0; a1 = b1; b0 = c0; b1 = c1; c0 = d0; c1 = d1;
    }
    if (tail) { tail[ch] = a0; tail[ch + 1] = a1; tail[CC + ch] = b0; tail[CC + ch + 1] = b1; tail[2 * CC + ch] = c0; tail[2 * CC + ch + 1] = c1; }
}

KERNEL(64) void k_recur(float *M, const float *rows, float *out, int n1, int n2, int commit) {
    const int hv = blockIdx.y, hk = hv % HK, r = blockIdx.x * 64 + threadIdx.x;
    uint64_t p = (uint64_t)(rows + hk * S), o = (uint64_t)out; unsigned db = (CC + 2 * hv - hk * S) * 4;
    uint64_t st = (uint64_t)(M + (size_t)hv * S * S + r * S); unsigned v0 = ((2 * HK + hv - hk) * S + r) * 4, v1 = v0 + RS * 4, vo = (hv * S + r) * 4;
    asm volatile((REC_ASM) : "+{s[96:97]}"(p), "+{s[104:105]}"(o), "+{v0}"(v0) : "{s98}"(db), "{v1}"(v1), "{v[2:3]}"(st), "{v4}"(n1), "{v5}"(n2), "{v6}"(vo), "{v7}"(commit)
                 : CLOB_SBANKS, "s99", "s100", "s101", "s102", "s103", "scc", "memory", "v8", "v9", R10(1), R10(2), R10(3), R10(4), R10(5), R10(6), R10(7), R10(8), R10(9), R10(10), R10(11), R10(12), R10(13), R10(14));
}

/* q and k norm, rotary positions, FP16 cache rows. Queries go to tiles of QC columns that share a key head:
 * qs[key head][tile][D/2 steps][16 words], one FP16 pair per word */
static constexpr int QH = H / HKV;                /* query heads per key head */
KERNEL(64) void k_qk(const float *qg, const float *k, const float *v, const float *qn, const float *kn, float eps, const float *rot, half *kc, half *vc, uint32_t *qs, int pos, int TT, int tiles, int first) {
    const int n = blockIdx.y, hh = first + blockIdx.x, lane = threadIdx.x, d0 = lane * 4;
    if (hh >= H + HKV) {
        const int h = hh - H - HKV; const f4 q = *(const f4u *)(v + (size_t)n * HKV * D + h * D + d0); half *o = vc + ((size_t)(pos + n) * HKV + h) * D + d0;
        for (int i = 0; i < 4; i++) o[i] = (half)q[i];
        return;
    }
    const bool isq = hh < H; const int h = isq ? hh : hh - H;
    f4 x = *(const f4u *)(isq ? qg + (size_t)n * 2 * H * D + h * 2 * D + d0 : k + (size_t)n * HKV * D + h * D + d0);
    const f4 w = *(const f4u *)((isq ? qn : kn) + d0);
    x = x * w * (1.0f / sqrtf(wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) / D + eps));
    f4 y; for (int i = 0; i < 4; i++) y[i] = xl<RD2 / 4>(x[i]);
    if (lane < 2 * RD2 / 4) {
        const float *r = rot + ((size_t)n * RD2 + (d0 & (RD2 - 1))) * 2;
        for (int i = 0; i < 4; i++) x[i] = lane < RD2 / 4 ? x[i] * r[2 * i] - y[i] * r[2 * i + 1] : y[i] * r[2 * i + 1] + x[i] * r[2 * i];
    }
    if (isq) {
        uint32_t *o = qs + ((size_t)((h / QH) * tiles + n / TT) * (D / 2) + lane * 2) * 16 + (n % TT) * QH + h % QH;
        o[0] = as<uint32_t>(h2{ (half)x.x, (half)x.y }); o[16] = as<uint32_t>(h2{ (half)x.z, (half)x.w });
    } else {
        half *o = kc + ((size_t)(pos + n) * HKV + h) * D + d0;
        for (int i = 0; i < 4; i++) o[i] = (half)x[i];
    }
}
/* Softmax attention for one key head and one tile of queries. Goes over the cache in segments with a running
 * maximum, so the scores never leave local memory. A single query also takes a tile of two: another tile size would
 * be compiled differently and round differently. */
static constexpr int SEG = 512;
template <int TT> KERNEL(256) void k_attn(const uint32_t *qs, const half *kc, const half *vc, float *o, int pos, int ntok, int tiles) {
    constexpr int NC = TT * QH;
    const int kh = blockIdx.x, tile = blockIdx.y, id = threadIdx.x, lane = id & 63, wv = id >> 6, last = pos + min(ntok, (tile + 1) * TT) - 1;
    __shared__ float sc[SEG][NC], wm[4][NC]; __shared__ uint32_t wt[SEG / 2][NC];
    const SCALAR_MEM u16x *q = (const SCALAR_MEM u16x *)(uintptr_t)(qs + (size_t)(kh * tiles + tile) * (D / 2) * 16);
    float acc[NC], sum[NC], top[NC];
    for (int c = 0; c < NC; c++) acc[c] = 0, sum[c] = 0, top[c] = -1e30f;
    for (int seg = 0; seg <= last; seg += SEG) {
        float mx[NC]; for (int c = 0; c < NC; c++) mx[c] = -1e30f;
        for (int part = 0; part < 2; part++) {
            const int p0 = seg + (part * 4 + wv) * 64, p = p0 + lane; float s[NC]; for (int c = 0; c < NC; c++) s[c] = 0;
            if (p0 <= last) {
                const uint32_t *kp = (const uint32_t *)(kc + ((size_t)min(p, last) * HKV + kh) * D);
                for (int i = 0; i < D / 2; i += 4) {
                    const u4 k4 = *(const u4u *)(kp + i);
#pragma unroll
                    for (int j = 0; j < 4; j++) { const u16x l = q[i + j];
#pragma unroll
                        for (int c = 0; c < NC; c++) s[c] = __builtin_amdgcn_fdot2(as<h2>((uint32_t)k4[j]), as<h2>((uint32_t)l[c]), s[c], false); }
                }
            }
            for (int c = 0; c < NC; c++) { const bool ok = p <= pos + tile * TT + c / QH && p <= last; s[c] = ok ? s[c] * 0.0625f : -1e30f; mx[c] = fmaxf(mx[c], s[c]); sc[(part * 4 + wv) * 64 + lane][c] = s[c]; }
        }
        for (int c = 0; c < NC; c++) { mx[c] = wmax(mx[c]); if (lane == 0) wm[wv][c] = mx[c]; }
        __syncthreads();
        for (int c = 0; c < NC; c++) {
            const float m = fmaxf(top[c], fmaxf(fmaxf(wm[0][c], wm[1][c]), fmaxf(wm[2][c], wm[3][c]))), r = expf(top[c] - m);
            acc[c] *= r; sum[c] *= r; top[c] = m;
            const h2 a = { (half)expf(sc[id * 2][c] - m), (half)expf(sc[id * 2 + 1][c] - m) };
            wt[id][c] = as<uint32_t>(a); mx[c] = wsum((float)a.x + (float)a.y);
        }
        __syncthreads();
        for (int c = 0; c < NC; c++) if (lane == 0) wm[wv][c] = mx[c];
        __syncthreads();
        for (int c = 0; c < NC; c++) sum[c] += wm[0][c] + wm[1][c] + wm[2][c] + wm[3][c];
        const half *vp = vc + ((size_t)seg * HKV + kh) * D + id;
        const int np = min(SEG, last - seg + 1);
        for (int i = 0; i < np; i += 2) {
            /* a value after the token has weight 0, but fdot2 rounds differently next to 0 * value than next to 0 * 0 */
            const half v0 = vp[(size_t)i * HKV * D], v1 = i + 1 < np ? vp[(size_t)(i + 1) * HKV * D] : (half)0;
#pragma unroll
            for (int t = 0; t < TT; t++) {
                const int own = pos + tile * TT + t - seg - i; const h2 v = { own >= 0 ? v0 : (half)0, own >= 1 ? v1 : (half)0 };
#pragma unroll
                for (int c = t * QH; c < (t + 1) * QH; c++) acc[c] = __builtin_amdgcn_fdot2(v, as<h2>(wt[i / 2][c]), acc[c], false);
            }
        }
        __syncthreads();
    }
    for (int c = 0; c < NC; c++) { const int n = tile * TT + c / QH; if (n < ntok) o[((size_t)n * H + kh * QH + c % QH) * D + id] = acc[c] / sum[c]; }
}
/* moves the live rows of the small-batch history to its front */
KERNEL(64) void k_compact(float *raw, float *rows, int from, int nraw, int nrows) {
    const int ch = blockIdx.x * 64 + threadIdx.x; float v[KC - 1 + AMD_MAX_PEND];
    if (ch < CC) { for (int i = 0; i < nraw; i++) v[i] = raw[(size_t)(from + i) * CC + ch]; for (int i = 0; i < nraw; i++) raw[(size_t)i * CC + ch] = v[i]; }
    for (int i = 0; i < nrows; i++) v[i] = rows[(size_t)(from + i) * RS + ch];
    for (int i = 0; i < nrows; i++) rows[(size_t)i * RS + ch] = v[i];
}

/* ---- host helpers ---- */
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
/* Rebuilds the page cache of the mapped file from 2 MB pages, in place. With 4 KB pages the GPU spends most of its
 * time on address translation: products run 2 to 3 times slower. Returns the share of the file that is huge. */
static double huge_pages(const void *map, size_t len) {
    constexpr size_t P = 2 << 20; const uintptr_t a = ((uintptr_t)map + P - 1) & ~(P - 1), b = ((uintptr_t)map + len) & ~(P - 1); size_t ok = 0;
    for (uintptr_t p = a; p < b; p += P) ok += madvise((void *)p, P, MADV_COLLAPSE) == 0;
    return b > a ? (double)ok * P / (b - a) : 0;
}

/* index of the largest value (the first one), and its softmax probability; written so that the compiler vectorizes it */
static int argmax(const float *l, int n) {
    float m[16]; for (int j = 0; j < 16; j++) m[j] = l[j];
    for (int i = 16; i + 16 <= n; i += 16) for (int j = 0; j < 16; j++) m[j] = l[i + j] > m[j] ? l[i + j] : m[j];
    float top = *std::max_element(m, m + 16); for (int i = n & ~15; i < n; i++) top = std::max(top, l[i]);
    int i = 0; for (; i + 16 <= n; i += 16) { int hit = 0; for (int j = 0; j < 16; j++) hit |= l[i + j] == top; if (hit) break; }
    while (i < n - 1 && l[i] != top) i++;
    return i;
}
static float softmax_at(const float *l, int n, int best) {
    double sum = 0; const float low = l[best] - 16;
    for (int i = 0; i < n; i += 256) { const int c = std::min(256, n - i); int any = 0; for (int j = 0; j < c; j++) any |= l[i + j] > low; if (any) for (int j = 0; j < c; j++) if (l[i + j] > low) sum += exp((double)l[i + j] - l[best]); }
    return (float)(1 / sum);
}

/* ---- for the stand-alone programs ---- */
#ifdef AMD_MAIN
#include <fcntl.h>
#include <map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

struct Gguf {
    const uint8_t *map = nullptr; size_t len = 0, p = 0; struct T { uint32_t type; std::vector<uint64_t> dim; const void *data; }; std::map<std::string, T> t; std::map<std::string, double> num; std::vector<int64_t> widths, signs; std::map<std::string, std::vector<int64_t>> ints; std::vector<std::string> vocab;
    template <class V> V rd() { V v; memcpy(&v, map + p, sizeof v); p += sizeof v; return v; }
    std::string str() { uint64_t n = rd<uint64_t>(); std::string s((const char *)map + p, n); p += n; return s; }
    double scalar(uint32_t ty) {
        switch (ty) { case 0: return rd<uint8_t>(); case 1: return rd<int8_t>(); case 2: return rd<uint16_t>(); case 3: return rd<int16_t>(); case 4: return rd<uint32_t>(); case 5: return rd<int32_t>();
        case 6: return rd<float>(); case 7: return rd<uint8_t>(); case 10: return (double)rd<uint64_t>(); case 11: return (double)rd<int64_t>(); case 12: return rd<double>(); }
        fprintf(stderr, "bad GGUF value type %u\n", ty); exit(1);
    }
    int fd = -1;      /* stays open: weights are also read from it */
    bool open(const char *path) {
        fd = ::open(path, O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { perror(path); return false; }
        len = st.st_size; void *v = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0); if (v == MAP_FAILED) { perror("mmap"); return false; }
        map = (const uint8_t *)v; if (memcmp(map, "GGUF", 4)) { fprintf(stderr, "%s: not a GGUF file\n", path); return false; }
        p = 8; const uint64_t nt = rd<uint64_t>(), nk = rd<uint64_t>();
        for (uint64_t i = 0; i < nk; i++) {
            const std::string k = str(); const uint32_t ty = rd<uint32_t>();
            if (ty == 8) { str(); continue; }
            if (ty != 9) { num[k] = scalar(ty); continue; }
            const uint32_t et = rd<uint32_t>(); const uint64_t n = rd<uint64_t>(); auto *dst = k == "prism.hadamard.sign_widths" ? &widths : k == "prism.hadamard.sign_values" ? &signs : nullptr;
            for (uint64_t j = 0; j < n; j++) if (et == 8) { if (k == "tokenizer.ggml.tokens") vocab.push_back(str()); else str(); } else { if (et == 10 || et == 11) { ints[k].push_back(rd<int64_t>()); continue; } const double x = scalar(et); if (dst) dst->push_back((int64_t)x); else if (et == 4 || et == 5) ints[k].push_back((int64_t)x); }
        }
        std::vector<std::pair<std::string, uint64_t>> off;
        for (uint64_t i = 0; i < nt; i++) { const std::string k = str(); T x; x.dim.resize(rd<uint32_t>()); for (auto &d : x.dim) d = rd<uint64_t>(); x.type = rd<uint32_t>(); off.push_back({ k, rd<uint64_t>() }); t[k] = x; }
        const size_t base = (p + 31) / 32 * 32; for (auto &[k, o] : off) t[k].data = map + base + o;
        return true;
    }
    const T &get(const std::string &k) { auto i = t.find(k); if (i == t.end()) { fprintf(stderr, "missing tensor %s\n", k.c_str()); exit(1); } return i->second; }
    const float *f(const std::string &k) { return (const float *)get(k).data; }
};
/* text of a token: the vocabulary stores bytes as printable code points (GPT-2 style) */
static std::string text(const Gguf &g, int id) {
    static std::map<int, int> inv; if (inv.empty()) { int n = 0; for (int b = 0; b < 256; b++) { const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174; inv[keep ? b : 256 + n++] = b; } }
    std::string o; const std::string &t = g.vocab[id];
    for (size_t i = 0; i < t.size();) { const unsigned char c = t[i]; int cp = c, k = 1; if (c >= 0xf0) { cp = c & 7; k = 4; } else if (c >= 0xe0) { cp = c & 15; k = 3; } else if (c >= 0xc0) { cp = c & 31; k = 2; }
        for (int j = 1; j < k; j++) cp = cp << 6 | (t[i + j] & 63);
        auto f = inv.find(cp); if (f != inv.end()) o += (char)f->second; else o += t.substr(i, k);
        i += k; }
    return o;
}
static void compare(const char *name, int layer, const float *a, const float *b, size_t n) {
    double ab = 0, aa = 0, bb = 0, mx = 0; for (size_t i = 0; i < n; i++) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; mx = std::max(mx, fabs((double)a[i] - b[i])); }
    double d = aa + bb - 2 * ab; printf("  %-24s %3d  cos %.7f  rel.err %.2e  max.err %.3g  rms %.3g\n", name, layer, ab / sqrt(aa * bb), sqrt(std::max(0.0, d) / bb), mx, sqrt(bb / n));
}
static std::vector<int32_t> read_tokens(const char *f) { std::vector<int32_t> v; FILE *fp = fopen(f, "r"); int x; if (!fp) { perror(f); exit(1); } while (fscanf(fp, "%d", &x) == 1) v.push_back(x); fclose(fp); return v; }
static long meminfo(const char *key) { FILE *f = fopen("/proc/meminfo", "r"); char k[64]; long v, r = 0; while (fscanf(f, "%63s %ld kB", k, &v) >= 2) if (!strncmp(k, key, strlen(key))) { r = v; break; } fclose(f); return r / 1024; }

struct Rng { uint64_t r = 88172645463325252ull; uint64_t operator()() { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; } float real() { return (float)((*this)() >> 40) / (1 << 24); } float sym() { return real() * 2 - 1; } };
static float f16(const void *p) { half h; memcpy(&h, p, 2); return (float)h; }
static bool report(const char *what, double err, double limit) { printf("%-44s largest error %.1e of the RMS value  %s\n", what, err, err <= limit ? "ok" : "FAILED"); return err <= limit; }
static double distance(const float *a, const double *b, size_t n) { double e = 0, s = 0; for (size_t i = 0; i < n; i++) { e = std::max(e, fabs(a[i] - b[i])); s += b[i] * b[i]; if (a[i] != a[i]) return INFINITY; } return e / sqrt(s / n); }
#endif
