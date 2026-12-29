/* AMD iGPU backend (HIP, RDNA3, wave64) for Hadamard-folded ternary Qwen3.5 models, in one file.
 *
 *  1. assembly loops, generated at compile time: ternary matrix product and delta-net recurrence
 *  2. kernels
 *  3. host side: buffers, session state, forward pass
 *  4. with -DAMD_MAIN: a small GGUF reader and a program that tests and times the backend by itself
 *
 * Weights are used in their native PTQ1_0 layout, straight from the mapped file: 28 bytes per 128 inputs,
 * qs[24] + qh[2] base-3 digits (byte = ceil(v*256/243), first digit = most significant), FP16 scale.
 */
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
#include "amd.h"
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

#ifndef AMD_SB
#define AMD_SB 32                /* activations per Q8 scale: 32 as in llama.cpp, or 128 */
#endif
static constexpr int SB = AMD_SB, NSC = 128 / SB;
/* model geometry the kernels are built for: Qwen3.5 27B, or 9B with -DAMD_9B. HAD = points of the Hadamard transform */
#ifdef AMD_9B
static constexpr int E = 4096, HV = 32, H = 16, HAD_N = 4096;
#else
static constexpr int E = 5120, HV = 48, H = 24, HAD_N = 1024;
#endif
static constexpr int S = 128, HK = 16, DI = HV * S, CC = (2 * HK + HV) * S, KC = 4;
static constexpr int HKV = 4, D = 256, RD2 = 32;
static constexpr int RS = CC + 128;      /* row of recurrent inputs: q, k, v, {decay, beta} per head */
static_assert(RS % 64 == 0 && 2 * HV < 128);
static constexpr int HB = HAD_N / 1024, HWG = 64 * HB;     /* 1024-value blocks per transform (one wave each), and the group that computes one */

/* ------------------------------------------------------------------------------------------------
 * 1. Assembly loops
 * ---------------------------------------------------------------------------------------------- */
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

/* Activation stream of one token tile (T tokens), per block of 128 inputs, padded to 64-byte lines. Items of
 * T words: PER = SB/4 steps of 4 x i8, FP32 scale, FP32 bias, then for the other scales PER steps and a scale.
 *   acc += d0 * (bias + sum_k scale_k * isum_k)
 * The loops use digits 0..2 instead of weights -1..1. The first four digits of a byte come out as 1 - weight, the
 * fifth as 1 + weight. So the scales are negative, the inputs of a fifth digit change sign, and the bias is
 * scale * (sum of the stored inputs), summed over the scales. */
static constexpr int PER = SB / 4, ITEMS = 33 + NSC, ITEM_BIAS = PER + 1;
constexpr __host__ __device__ int item_step(int s) { return s + s / PER + (s >= PER); }
constexpr __host__ __device__ int item_scale(int k) { return k * (PER + 1) + PER + (k > 0); }
constexpr __host__ __device__ int tile_lines(int T) { return (ITEMS + 16 / T - 1) / (16 / T); }
/* Up to TEAM tokens go to the teams (below) in one tile of any size, without padding. Not the widest matrix. */
static constexpr int TEAM = AMD_MAX_PEND;
constexpr __host__ __device__ bool by_team(int n, int K) { return n <= TEAM && K <= (n < 8 ? 6144 : 5120); }     /* 12 waves with 8 tokens need too many registers */
constexpr __host__ __device__ int block_words(int T, int K) { return by_team(T, K) ? (ITEMS * T + 1) & ~1 : tile_lines(T) * 16; }

/* Ternary matrix product: 64 weight rows in the lanes, T tokens broadcast to all lanes. This part turns the
 * 28 bytes of a block into 32 registers of 4 digits. Bytes are spread over 16-bit lanes; multiplying by 9 moves the
 * next two digits, as a number 0..8, into the high byte, and v_perm looks both up in 8-entry tables (index 8 gives
 * the sign of entry 1, which is the right 0). The 24-bit multiply drops the old digits of the upper lane by itself;
 * those of the lower lane pile up and are subtracted after the bytes are gathered. */
struct PtqGen {
    Txt o; int lab = 0;
    int eo[8]{}, dg[12]{}, d[8]{};               /* registers of the spread bytes, of digits in work, and of the finished digits of the current 8 steps */
    constexpr void v(const char *op, int dst) { o << op << " v" << dst << ", "; }
    constexpr void consts() { o << "s_mov_b32 s101, 0x07030501\ns_mov_b32 s102, 0x01020202\ns_mov_b32 s103, 0x00000101\ns_mov_b32 vcc_lo, 0x02000102\ns_mov_b32 vcc_hi, 0x01020001\n"; }
    constexpr void wload(int buf, int n, int off, int sg = 98) {     /* n words per row */
        int i = 0;
        auto end = [&](int i) { o << "], v0, s[" << sg << ":" << sg + 1 << "] offset:" << off + i * 4 << "\n"; };
        for (; i + 4 <= n; i += 4) { o << "global_load_b128 v[" << buf + i << ":" << buf + i + 3; end(i); }
        if (n - i == 1) { o << "global_load_b32 v" << buf + i << ", v0, s[" << sg << ":" << sg + 1 << "] offset:" << off + i * 4 << "\n"; } else if (n > i) { o << (n - i == 3 ? "global_load_b96 v[" : "global_load_b64 v[") << buf + i << ":" << buf + n - 1; end(i); }
    }
    constexpr void split(int i, int raw) { v("v_and_b32_e32", eo[i]); o << "0x00ff00ff, v" << raw << "\n"; v("v_perm_b32", eo[4 + i]); o << "0, v" << raw << ", 0x0c030c01\n"; }
    constexpr void mul(int r, int by) { v("v_mul_u32_u24_e32", r); o << by << ", v" << r << "\n"; }
    constexpr void mul2(int i, int by) { mul(eo[i], by); mul(eo[4 + i], by); }
    constexpr void gather(int dst, int hi, int lo) { v("v_perm_b32", dst); o << "v" << hi << ", v" << lo << ", s101\n"; }
    constexpr void first(int dst, int sel) { v("v_perm_b32", dst); o << "s103, s102, v" << sel << "\n"; }
    constexpr void second(int dst, int sel) { v("v_perm_b32", dst); o << "vcc_hi, vcc_lo, v" << sel << "\n"; }
    constexpr void drop(int dst, int old, int by, int cur) { v("v_mad_i32_i16", dst); o << "v" << old << ", -" << by << ", v" << cur << "\n"; }
    /* digits of steps 8*q .. 8*q+7 from the block in v[X..X+6]; four words at a time to keep dependent operations apart */
    constexpr void digits(int q, int X) {
        const int *x = dg, *y = dg + 4, *z = dg + 8; auto out = [&](int a, int b, int c, int e, int f, int g, int h, int i) { d[0] = a; d[1] = b; d[2] = c; d[3] = e; d[4] = f; d[5] = g; d[6] = h; d[7] = i; };
        if (q == 0) {
            for (int i = 0; i < 4; i++) split(i, X + i);
            for (int i = 0; i < 4; i++) mul2(i, 9);
            for (int i = 0; i < 4; i++) gather(z[i], eo[4 + i], eo[i]);
            for (int i = 0; i < 4; i++) first(x[i], z[i]);
            for (int i = 0; i < 4; i++) second(y[i], z[i]);
            out(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]);
        } else if (q == 1) {
            for (int i = 0; i < 4; i++) mul2(i, 9);
            for (int i = 0; i < 4; i++) gather(x[i], eo[4 + i], eo[i]);
            for (int i = 0; i < 4; i++) drop(y[i], z[i], 9, x[i]);
            for (int i = 0; i < 4; i++) first(z[i], y[i]);
            for (int i = 0; i < 4; i++) second(y[i], y[i]);
            out(z[0], z[1], z[2], z[3], y[0], y[1], y[2], y[3]);
        } else if (q == 2) {
            for (int i = 0; i < 4; i++) mul2(i, 3);
            for (int i = 0; i < 4; i++) gather(y[i], eo[4 + i], eo[i]);
            for (int i = 0; i < 4; i++) drop(y[i], x[i], 3, y[i]);
            for (int i = 0; i < 2; i++) split(i, X + 4 + i);
            for (int i = 0; i < 2; i++) mul2(i, 9);
            for (int i = 0; i < 2; i++) gather(z[i], eo[4 + i], eo[i]);
            for (int i = 0; i < 2; i++) first(x[i], z[i]);
            for (int i = 0; i < 2; i++) second(x[2 + i], z[i]);
            out(y[0], y[1], y[2], y[3], x[0], x[1], x[2], x[3]);
        } else {                                 /* the last two bytes hold four digits each: two rounds, one gather */
            const int a = eo[2], b = eo[3];
            v("v_perm_b32", a); o << "0, v" << X + 6 << ", 0x0c010c00\n";
            for (int i = 0; i < 2; i++) mul2(i, 9);
            mul(a, 9);
            for (int i = 0; i < 2; i++) gather(x[i], eo[4 + i], eo[i]);
            v("v_and_b32_e32", b); o << "0x00ff00ff, v" << a << "\n";
            for (int i = 0; i < 2; i++) drop(y[i], z[i], 9, x[i]);
            for (int i = 0; i < 2; i++) mul2(i, 3);
            mul(b, 9);
            for (int i = 0; i < 2; i++) first(z[i], y[i]);
            for (int i = 0; i < 2; i++) second(y[i], y[i]);
            for (int i = 0; i < 2; i++) gather(y[2 + i], eo[4 + i], eo[i]);
            gather(z[2], b, a);
            for (int i = 0; i < 2; i++) drop(y[2 + i], x[i], 3, y[2 + i]);
            first(x[2], z[2]); second(x[3], z[2]);
            out(z[0], z[1], y[0], y[1], y[2], y[3], x[2], x[3]);
        }
    }
    constexpr void dot(int acc, int dig, const char *cls, int act, bool start) {
        v("v_dot4_i32_iu8", acc); o << "v" << dig << ", " << cls << act << ", ";
        if (start) o << "0"; else o << "v" << acc;
        o << " neg_lo:[0,1,0]\n";
    }
    constexpr void cvt(int r) { v("v_cvt_f32_i32_e32", r); o << "v" << r << "\n"; }
    constexpr void fmac(int acc, const char *cls, int a, int b) { v("v_fmac_f32_e32", acc); o << cls << a << ", v" << b << "\n"; }
    constexpr void fma(int dst, const char *cls, int a, int b, int c) { v("v_fma_f32", dst); o << cls << a << ", v" << b << ", " << cls << c << "\n"; }
    constexpr void zero(int r) { v("v_mov_b32_e32", r); o << "0\n"; }
    constexpr void block_scale(int D0, int X) { v("v_lshrrev_b32_e32", D0); o << "16, v" << X + 6 << "\n"; v("v_cvt_f32_f16_e32", D0); o << "v" << D0 << "\n"; }
};

/* Every wave takes 64 rows from start to end; the activations stream through scalar loads. These return out of
 * order, so two banks of 48 SGPRs alternate: one is consumed while the other is in flight. */
template <int T> struct Ptq {
    static constexpr int GB = T == 16 ? 1 : T == 8 ? 2 : 4, IPL = 16 / T, LPB = tile_lines(T), LINES = LPB * GB;     /* GB blocks are fetched at a time */
    static constexpr int groups() { int g = (LINES + 2) / 3; g += g & 1; return g < 2 ? 2 : g; }
    static constexpr int G = groups();
    static constexpr int NW = 7 * GB, W0 = 1, EO = W0 + NW * (GB > 1 ? 2 : 1), DG = EO + 8, D0 = DG + 12, ACC = (D0 + 4) & ~3, BA = ACC + T, IA = BA + T, NV = IA + T;
    struct Gen : PtqGen {
        int cur = -1;
        constexpr Gen() { for (int i = 0; i < 8; i++) eo[i] = Ptq::EO + i; for (int i = 0; i < 12; i++) dg[i] = Ptq::DG + i; }
        constexpr int gsize(int g) const { return LINES / G + (g >= G - LINES % G); }
        constexpr int gfirst(int g) const { int n = 0; for (int i = 0; i < g; i++) n += gsize(i); return n; }
        constexpr void load(int g, bool wrap) {
            for (int i = 0; i < gsize(g); i++) {
                int r = (g & 1) * 48 + i * 16;
                o << "s_load_b512 s[" << r << ":" << r + 15 << "], s[96:97], " << (gfirst(g) + i) * 64 + (wrap ? LINES * 64 : 0) << "\n";
            }
        }
        constexpr void open() { cur++; o << "s_waitcnt lgkmcnt(0)\n"; if (cur + 1 < G) load(cur + 1, false); else load(0, true); }
        constexpr int group(int ln) const { int g = 0; while (ln >= gfirst(g) + gsize(g)) g++; return g; }
        constexpr int sreg(int blk, int item) {
            const int ln = blk * LPB + item / IPL, g = group(ln);
            while (cur < g) open();
            return (g & 1) * 48 + (ln - gfirst(g)) * 16 + (item % IPL) * T;
        }
        constexpr void prefetch(int Y) {         /* next weights; skipped after the last ones, so nothing past the row is read */
            o << "s_cmp_lt_i32 s100, 2\ns_cbranch_scc1 .Lptqs" << lab << "%=\n";
            o << "s_add_u32 s98, s98, " << 28 * GB << "\ns_addc_u32 s99, s99, 0\n"; wload(Y, NW, 0);
            o << ".Lptqs" << lab << "%=:\n"; lab++;
        }
        constexpr void body(int X, int Y) {
            cur = -1;
            for (int blk = 0; blk < GB; blk++) {
                const int XB = X + 7 * blk;
                if (blk == 0) { o << "s_waitcnt vmcnt(0)\n"; if (GB > 1) prefetch(Y); }
                block_scale(D0, XB);
                for (int q = 0; q < 4; q++) {
                    digits(q, XB);
                    if (q == 3 && GB == 1) prefetch(Y);
                    for (int i = 0; i < 8; i++) { const int st = 8 * q + i, s = sreg(blk, item_step(st)); for (int t = 0; t < T; t++) dot(IA + t, d[i], "s", s + t, st % PER == 0); }
                    if ((8 * q + 8) % PER) continue;
                    const int k = (8 * q + 7) / PER;
                    for (int t = 0; t < T; t++) cvt(IA + t);
                    int s = sreg(blk, item_scale(k));       /* no fused add of the bias: it can be in another bank, and all T must round alike */
                    if (k) for (int t = 0; t < T; t++) fmac(BA + t, "s", s + t, IA + t);
                    else {
                        for (int t = 0; t < T; t++) { v("v_mul_f32_e32", BA + t); o << "s" << s + t << ", v" << IA + t << "\n"; }
                        s = sreg(blk, ITEM_BIAS); for (int t = 0; t < T; t++) { v("v_add_f32_e32", BA + t); o << "s" << s + t << ", v" << BA + t << "\n"; }
                    }
                }
                for (int t = 0; t < T; t++) fmac(ACC + t, "v", D0, BA + t);
            }
            while (cur < G - 1) open();
            o << "s_add_u32 s96, s96, " << LINES * 64 << "\ns_addc_u32 s97, s97, 0\ns_add_i32 s100, s100, -1\ns_cmp_eq_i32 s100, 0\n";
        }
    };
    static constexpr Txt make() {
        Gen g; g.consts(); g.wload(W0, NW, 0);
        for (int t = 0; t < T; t++) g.zero(ACC + t);
        g.load(0, false);
        g.o << ".p2align 6\n.Lptq%=:\n";
        if (GB > 1) { g.body(W0, W0 + NW); g.o << "s_cbranch_scc1 .Lptqe%=\n"; g.body(W0 + NW, W0); }
        else g.body(W0, W0);
        g.o << "s_cbranch_scc0 .Lptq%=\n.Lptqe%=:\ns_waitcnt vmcnt(0) lgkmcnt(0)\n";
        return g.o;
    }
    static constexpr bool scratch(int v) { return (v >= 1 && v < ACC) || (v >= ACC + T && v < NV); }
};

/* Small batches are limited by memory, and there it matters which reads happen at the same time. Here a team of
 * C waves shares 64 rows: every wave owns 8 blocks of the row (4 if
 * there are more tokens than waves to add them up), and all move to the next 64 rows together, so the
 * team reads one contiguous piece of memory after the other (load-only tests: 72 instead of 55 GB/s). Half a wave's
 * share of a row is in use while the other half is in flight. More reads in flight are slower: they push each other
 * out of the 2 MB cache.
 * The activations of these blocks stream through scalar loads as in the plain loop, over and over.
 * Partial sums meet in local memory: two buffers of [T][64 rows][PS = blocks of a row / 4], added in a fixed order by the first T waves. Each covers 4 blocks,
 * so that a token gets the same result, bit by bit, whatever the number of tokens.
 *   v0 = weight offset, v1, v2 = local write and read address, v3 = result offset, v5 = weight step after the row,
 *   v6 = result step, v7 = 1 if the wave adds up a token, v8, v9 = sum of the two local addresses of each kind;
 *   s[96:97] = activations, s[98:99] = weights, s[104:105] = results, s100 = steps */
template <int T, int C, int NB_> struct Team {
    static constexpr int NB = NB_, PS = C * NB / 4, GB = NB / 2, NW = 7 * GB, BW = block_words(T, 5120), LINES = (NB * BW + 15) / 16;
    static constexpr int groups() { int g = (LINES + 2) / 3; g += g & 1; return g < 2 ? 2 : g; }
    static constexpr int G = groups(), W0 = 10, EO = W0 + 2 * NW, D0 = EO + 20, ACC = D0 + 1, BA = ACC + T, IA = BA + T, NV = IA + T;
    static_assert(T <= C && NV <= 168);
    struct Gen : PtqGen {
        int cur = -1, from[G + 1]{}, bank[LINES]{}; bool due = false;
        constexpr Gen() { for (int i = 0; i < 8; i++) eo[i] = EO + i; for (int i = 0; i < 12; i++) dg[i] = EO + 8 + i; for (int g = 0; g < G; g++) { from[g + 1] = from[g] + LINES / G + (g >= G - LINES % G); for (int i = from[g]; i < from[g + 1]; i++) bank[i] = g; } }
        constexpr int group(int w) const { return bank[w / 16]; }
        constexpr void load(int g) {
            for (int i = 0; i < from[g + 1] - from[g]; i++) { const int r = (g & 1) * 48 + i * 16; o << "s_load_b512 s[" << r << ":" << r + 15 << "], s[96:97], " << (from[g] + i) * 64 << "\n"; }
        }
        constexpr void refill() {
            if (!due) return;
            due = false;
            load(cur + 1 < G ? cur + 1 : 0);
        }
        /* scalar register of word w; words up to `last` are used together with it. A bank is refilled once nothing reads it any more */
        constexpr int sreg(int w, int last) {
            if (cur < 0 || group(w) >= cur) refill();
            while (cur < group(last)) { refill(); o << "s_waitcnt lgkmcnt(0)\n"; cur++; due = true; if (group(w) >= cur) refill(); }
            return where(w);
        }
        constexpr int where(int w) const { return (group(w) & 1) * 48 + w - from[group(w)] * 16; }
    };
    static constexpr Txt make() {
        Gen g; Txt &o = g.o; g.consts();
        g.wload(W0, NW, 0); g.load(0);
        for (int t = 0; t < T; t++) g.zero(ACC + t);
        o << ".p2align 6\n.Lteam%=:\n";
        for (int c = 0; c < 2; c++) {
            const int X = W0 + c * NW, Y = W0 + (1 - c) * NW;
            o << "s_waitcnt vmcnt(0)\n";
            if (c == 0) g.wload(Y, NW, NW * 4);
            else { o << "s_cmp_lt_i32 s100, 2\ns_cbranch_scc1 .Lteaml%=\nv_add_nc_u32_e32 v0, v0, v5\n"; g.wload(Y, NW, 0); o << ".Lteaml%=:\n"; }
            for (int b = 0; b < GB; b++) {
                const int XB = X + 7 * b, base = (c * GB + b) * BW;
                g.block_scale(D0, XB);
                for (int q = 0; q < 4; q++) {
                    g.digits(q, XB);
                    for (int i = 0; i < 8; i++) for (int t = 0; t < T; t++) { const int w = base + item_step(8 * q + i) * T + t; g.dot(IA + t, g.d[i], "s", g.sreg(w, w), (8 * q + i) % PER == 0); }
                    if ((8 * q + 8) % PER) continue;
                    const int k = (8 * q + 7) / PER, ws = base + item_scale(k) * T, wb = base + ITEM_BIAS * T;
                    for (int t = 0; t < T; t++) g.cvt(IA + t);
                    for (int t = 0; t < T; t++)
                        if (k) g.fmac(BA + t, "s", g.sreg(ws + t, ws + t), IA + t);
                        else { const int a = g.sreg(ws + t, wb + t); g.fma(BA + t, "s", a, IA + t, g.where(wb + t)); }
                }
                for (int t = 0; t < T; t++) g.fmac(ACC + t, "v", D0, BA + t);
            }
            if (NB == 8 && c == 0) for (int t = 0; t < T; t++) { o << "ds_store_b32 v1, v" << ACC + t << " offset:" << t * 64 * PS * 4 << "\n"; g.zero(ACC + t); }
        }
        while (g.cur < G - 1) (void)g.sreg(g.from[g.cur + 1] * 16, g.from[g.cur + 1] * 16);
        g.refill();
        for (int t = 0; t < T; t++) o << "ds_store_b32 v1, v" << ACC + t << " offset:" << t * 64 * PS * 4 + (NB == 8) * 4 << "\n";
        o << "v_readfirstlane_b32 s48, v7\ns_waitcnt lgkmcnt(0)\ns_barrier\ns_cmp_eq_i32 s48, 0\ns_cbranch_scc1 .Lteamn%=\n";
        for (int i = 0; i < PS; i++) o << "ds_load_b32 v" << EO + i << ", v2 offset:" << i * 4 << "\n";
        o << "s_waitcnt lgkmcnt(0)\n";
        for (int i = 1; i < PS; i++) o << "v_add_f32_e32 v" << EO << ", v" << EO << ", v" << EO + i << "\n";
        o << "global_store_b32 v3, v" << EO << ", s[104:105]\n.Lteamn%=:\nv_sub_nc_u32_e32 v1, v8, v1\nv_sub_nc_u32_e32 v2, v9, v2\nv_add_nc_u32_e32 v3, v6, v3\n";
        for (int t = 0; t < T; t++) g.zero(ACC + t);
        o << "s_add_i32 s100, s100, -1\ns_cmp_lg_i32 s100, 0\ns_cbranch_scc1 .Lteam%=\ns_waitcnt vmcnt(0) lgkmcnt(0)\n";
        return o;
    }
    static constexpr bool scratch(int v) { return v == 4 || (v >= W0 && v < NV); }
};
template <class P> inline constexpr Txt LOOP_ASM = P::make();
/* entry V of the clobber list; registers that are operands or unused are replaced by v4, which every loop overwrites */
template <class P, int V> inline constexpr Reg LOOP_CLB = [] { static_assert(P::scratch(4)); Txt t; t << "v" << (P::scratch(V) ? V : 4); Reg r; for (size_t i = 0; i < t.n; i++) r.s[i] = t.s[i]; r.n = t.n; return r; }();
/* constraints for fixed vector registers: {v5} or {v[5:6]} */
constexpr Reg vreg(const char *pre, int a, int n = 1) {
    Txt t; t << pre; if (n == 1) t << "{v" << a << "}"; else t << "{v[" << a << ":" << a + n - 1 << "]}";
    Reg r; for (size_t i = 0; i < t.n; i++) r.s[i] = t.s[i];
    r.n = t.n; return r;
}
template <int V, int N = 1> inline constexpr Reg VIN = vreg("", V, N);
template <int V, int N = 1> inline constexpr Reg VOUT = vreg("=", V, N);
template <int V> inline constexpr Reg VIO = vreg("+", V);

/* s32 is the unused stack pointer: reserved, so it never holds a live value and must not be listed */
#define S10(d) "s" #d "0", "s" #d "1", "s" #d "2", "s" #d "3", "s" #d "4", "s" #d "5", "s" #d "6", "s" #d "7", "s" #d "8", "s" #d "9"
#define CLOB_SBANKS "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", S10(1), S10(2), "s30", "s31", "s33", "s34", "s35", "s36", "s37", "s38", "s39", S10(4), S10(5), S10(6), S10(7), S10(8), "s90", "s91", "s92", "s93", "s94", "s95"
#define V10(P, d) (LOOP_CLB<P, d##0>), (LOOP_CLB<P, d##1>), (LOOP_CLB<P, d##2>), (LOOP_CLB<P, d##3>), (LOOP_CLB<P, d##4>), (LOOP_CLB<P, d##5>), (LOOP_CLB<P, d##6>), (LOOP_CLB<P, d##7>), (LOOP_CLB<P, d##8>), (LOOP_CLB<P, d##9>)
#define CLOB_VGPRS(P) (LOOP_CLB<P, 1>), (LOOP_CLB<P, 2>), (LOOP_CLB<P, 3>), (LOOP_CLB<P, 4>), (LOOP_CLB<P, 5>), (LOOP_CLB<P, 6>), (LOOP_CLB<P, 7>), (LOOP_CLB<P, 8>), (LOOP_CLB<P, 9>), \
    V10(P, 1), V10(P, 2), V10(P, 3), V10(P, 4), V10(P, 5), V10(P, 6), V10(P, 7), V10(P, 8), V10(P, 9), V10(P, 10), V10(P, 11), V10(P, 12), V10(P, 13), V10(P, 14), V10(P, 15), V10(P, 16)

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

/* ------------------------------------------------------------------------------------------------
 * 2. Kernels
 * ---------------------------------------------------------------------------------------------- */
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

/* normalized Walsh-Hadamard transform of 1024 values, 16 consecutive ones per lane */
template <int X> DEV void butterfly(float (&v)[16], int lane) {
    const float s = (lane & X) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = fmaf(s, v[i], xl<X>(v[i]));
}
DEV void had1024(float (&v)[16], int lane) {
#pragma unroll
    for (int h = 1; h < 16; h *= 2)
#pragma unroll
        for (int i = 0; i < 16; i += 2 * h)
#pragma unroll
            for (int j = i; j < i + h; j++) { float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
    butterfly<1>(v, lane); butterfly<2>(v, lane); butterfly<4>(v, lane); butterfly<8>(v, lane); butterfly<16>(v, lane); butterfly<32>(v, lane);
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] *= 0.03125f;
}
/* the same for blocks of HAD_N values: HB waves, wave b holds the 1024 values of block b */
typedef float Mix[HB > 1 ? HB : 1][HB > 1 ? 1024 : 1];
DEV void hadamard(float (&v)[16], int lane, int b, Mix &mix) {
    had1024(v, lane);
    if constexpr (HB == 4) {
        b &= 3; for (int i = 0; i < 16; i++) mix[b][lane * 16 + i] = v[i];
        __syncthreads();
        const float s1 = b & 1 ? -0.5f : 0.5f, s2 = b & 2 ? -0.5f : 0.5f, s3 = (b == 1 || b == 2) ? -0.5f : 0.5f;
        for (int i = 0; i < 16; i++) { const int k = lane * 16 + i; v[i] = 0.5f * mix[0][k] + s1 * mix[1][k] + s2 * mix[2][k] + s3 * mix[3][k]; }
    }
}
DEV void flip(float (&v)[16], uint32_t bits) {   /* bit j set: negate value j */
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = as<float>(as<uint32_t>(v[i]) ^ ((bits << (31 - i)) & 0x80000000u));
}
/* Q8 in the format of the ternary product; dst = first word of the 1024-input block for this token column, bw = words per 128 inputs */
DEV void put_ptq(const float (&v)[16], int lane, uint32_t *dst, int T, int bw) {
    float m = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(v[i]));
    m = fmaxf(m, xl<1>(m));
    if constexpr (SB == 128) { m = fmaxf(m, xl<2>(m)); m = fmaxf(m, xl<4>(m)); }
    const float id = m > 0 ? 127.0f / m : 0.0f, d = m * (1.0f / 127.0f);
    dst += (lane >> 3) * bw;
    const int l8 = lane & 7; int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float s = l8 == 4 || (l8 == 7 && i < 2) ? -id : id; uint32_t w = 0;      /* steps 16..19, 28, 29: fifth digits */
#pragma unroll
        for (int j = 0; j < 4; j++) {            /* the last 8 inputs: two pairs of digits per byte, see PtqGen::digits */
            const float x = i < 2 ? v[i * 4 + j] : l8 == 7 ? v[8 + (i - 2) * 2 + (j & 1) * 4 + (j >> 1)] : v[i * 4 + j];
            w |= ((uint32_t)(int)rintf(x * s) & 255u) << (8 * j);
        }
        sum = __builtin_amdgcn_sudot4(true, w, false, 0x01010101u, sum, false);
        dst[item_step(l8 * 4 + i) * T] = w;
    }
    sum += xl<1>(sum);
    if constexpr (SB == 128) { sum += xl<2>(sum); sum += xl<4>(sum); }
    float bias = d * (float)sum;
    if constexpr (SB == 32) { bias += xl<2>(bias); bias += xl<4>(bias); }
    if (l8 % (SB / 16) == 0) dst[item_scale(l8 / (SB / 16)) * T] = as<uint32_t>(-d);
    if (l8 == 0) dst[ITEM_BIAS * T] = as<uint32_t>(bias);
}
/* Q8 for Q4_0 rows. Per 32 inputs, T words each: -8 * sum (the weights are used as 0..15), 8 steps of 4 x i8,
 * FP32 scale; padded to 64-byte lines */
constexpr __host__ __device__ int q4_lines(int T) { return (10 + 16 / T - 1) / (16 / T); }
DEV void put_q4(const float (&v)[16], int lane, uint32_t *dst, int T) {
    float m = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(v[i]));
    m = fmaxf(m, xl<1>(m));
    const float id = m > 0 ? 127.0f / m : 0.0f; int sum = 0;
    dst += (lane >> 1) * q4_lines(T) * 16;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) w |= ((uint32_t)(int)rintf(v[i * 4 + j] * id) & 255u) << (8 * j);
        sum = __builtin_amdgcn_sudot4(true, w, false, 0x01010101u, sum, false);
        dst[(1 + (lane & 1) * 4 + i) * T] = w;
    }
    sum += xl<1>(sum);
    if (lane & 1) dst[9 * T] = as<uint32_t>(m * (1.0f / 127.0f)); else dst[0] = (uint32_t)(-8 * sum);
}
/* Quantized input of the next matrix. HAD: sign flips, transform, ternary format; otherwise Q4_0 format */
template <bool HAD> DEV void put(float (&v)[16], int lane, const uint16_t *sign, uint32_t *A, int K, int n, int T, int block1024, Mix &mix) {
    if constexpr (HAD) { flip(v, sign[block1024 * 64 + lane]); hadamard(v, lane, block1024, mix); put_ptq(v, lane, A + ((size_t)(n / T) * (K / 128) + block1024 * 8) * block_words(T, K) + n % T, T, block_words(T, K)); }
    else put_q4(v, lane, A + ((size_t)(n / T) * (K / 32) + block1024 * 32) * q4_lines(T) * 16 + n % T, T);
}

KERNEL(HWG) void k_embed(const int *tok, const uint8_t *embd, const uint16_t *sign, float *x) {
    const int n = blockIdx.y, b = blockIdx.x * HB + (threadIdx.x >> 6), lane = threadIdx.x & 63, base = (lane & 7) * 16;
    const uint8_t *q = embd + (size_t)tok[n] * (E / 128 * 28) + (b * 8 + (lane >> 3)) * 28;
    const float d = (float)*(const half *)(q + 26);
    float v[16];
    for (int j = 0; j < 16; j++) {
        const int i = base + j; int p, c;
        if (i < 80) { p = i / 16; c = i % 16; } else if (i < 120) { p = (i - 80) / 8; c = 16 + (i - 80) % 8; } else { p = (i - 120) / 2; c = 24 + (i - 120) % 2; }
        const uint32_t m = p == 0 ? 1 : p == 1 ? 3 : p == 2 ? 9 : p == 3 ? 27 : 81;
        v[j] = d * (float)((int)((((q[c] * m) & 255u) * 3u) >> 8) - 1);
    }
    __shared__ Mix mix; hadamard(v, lane, b, mix); flip(v, sign[b * 64 + lane]);
    st16(x + (size_t)n * E + b * 1024 + lane * 16, v);
}

/* x += res; y = rmsnorm(x) * w; A = quantized y as inputs [1024*b0, +E) of a matrix with K inputs */
template <bool HAD> KERNEL(E / 16) void k_prep(int T, float *x, const float *res, const float *w, float eps, const uint16_t *sign, float *y, uint32_t *A, int K, int b0) {
    const int n = blockIdx.x, id = threadIdx.x, lane = id & 63, b = id >> 6;
    __shared__ float part[E / 1024]; __shared__ Mix mix;
    float v[16]; float *px = x + (size_t)n * E + id * 16;
    ld16(px, v);
    if (res) { float r[16]; ld16(res + (size_t)n * E + id * 16, r); for (int i = 0; i < 16; i++) v[i] += r[i]; st16(px, v); }
    float s = 0;
    for (int i = 0; i < 16; i++) s = fmaf(v[i], v[i], s);
    s = wsum(s);
    if (lane == 0) part[b] = s;
    __syncthreads();
    s = 0; for (int i = 0; i < E / 1024; i++) s += part[i];
    const float k = 1.0f / sqrtf(s / E + eps);
    float g[16]; ld16(w + id * 16, g);
    for (int i = 0; i < 16; i++) v[i] = v[i] * k * g[i];
    if (y) st16(y + (size_t)n * E + id * 16, v);
    if (A) put<HAD>(v, lane, sign, A, K, n, T, b0 + b, mix);
}

struct Mats { const uint8_t *w[3]; float *y[3]; int ld[3], end[3]; };    /* up to three matrices with the same input; end = running row count */
template <int T> struct vecT { typedef float type __attribute__((ext_vector_type(T))); };
template <> struct vecT<1> { typedef float type; };
template <int T, int WG> KERNEL(WG) void k_gemm(Mats m, int K, const uint32_t *A) {
    const int r0 = blockIdx.y * WG, i = r0 < m.end[0] ? 0 : r0 < m.end[1] ? 1 : 2, r = r0 - (i ? m.end[i - 1] : 0), nb = K / 128, rb = nb * 28;
    uint64_t a = (uint64_t)(A + (size_t)blockIdx.x * nb * tile_lines(T) * 16), w = (uint64_t)(m.w[i] + (size_t)r * rb);
    unsigned off = threadIdx.x * rb; int cnt = nb / Ptq<T>::GB; typename vecT<T>::type acc; typedef Ptq<T> P;
    asm volatile((LOOP_ASM<P>) : (VOUT<P::ACC, T>)(acc), "+{s[96:97]}"(a), "+{s[98:99]}"(w), "+{s100}"(cnt) : "{v0}"(off)
                 : CLOB_SBANKS, "s101", "s102", "s103", "vcc", "scc", CLOB_VGPRS(P));
    float *y = m.y[i] + (size_t)blockIdx.x * T * m.ld[i] + r + threadIdx.x;
    if constexpr (T == 1) *y = acc;
    else for (int t = 0; t < T; t++) y[(size_t)t * m.ld[i]] = acc[t];
}

/* The same by teams of C waves; NG = gridDim.x groups that run side by side take the row blocks in turn */
template <int T, int C, int NB> KERNEL(C * 64) void k_team(Mats m, int K, const uint32_t *A) {
    typedef Team<T, C, NB> P; __shared__ float part[2][T][64][P::PS];
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), g = blockIdx.x, NG = gridDim.x, rb = K / 128 * 28, sums = (int)lds(part), buf = sizeof(part) / 2;
    for (int i = 0; i < 3; i++) {
        const int before = i ? m.end[i - 1] / 64 : 0, blocks = m.end[i] / 64 - before, b0 = (g + NG - before % NG) % NG; int n = (blocks - b0 + NG - 1) / NG; if (blocks <= 0 || n <= 0) continue;
        const int a1 = sums + (lane * P::PS + wv * NB / 4) * 4, a2 = sums + ((wv < T ? wv : 0) * 64 + lane) * P::PS * 4;
        uint64_t w = (uint64_t)m.w[i], a = (uint64_t)(A + wv * P::NB * P::BW); unsigned v0 = (b0 * 64 + lane) * rb + wv * P::NB * 28, v1 = a1, v2 = a2, v3 = (wv * m.ld[i] + b0 * 64 + lane) * 4;
        asm volatile((LOOP_ASM<P>) : "+{s[96:97]}"(a), "+{s[98:99]}"(w), "+{s100}"(n), "+{v0}"(v0), "+{v1}"(v1), "+{v2}"(v2), "+{v3}"(v3)
                     : "{v5}"(NG * 64 * rb), "{v6}"(NG * 64 * 4), "{v7}"((int)(wv < T)), "{v8}"(2 * a1 + buf), "{v9}"(2 * a2 + buf), "{s[104:105]}"((uint64_t)m.y[i])
                     : CLOB_SBANKS, "s101", "s102", "s103", "vcc", "scc", "memory", CLOB_VGPRS(P));
        __syncthreads();
    }
}

/* The same for Q4_0 rows (draft layer): 18 bytes per 32 inputs, FP16 scale, low nibbles first */
template <int T, int WG> KERNEL(WG) void k_gemm4(Mats m, int K, const uint32_t *A) {
    constexpr int L = q4_lines(T) * 16;
    const int r0 = blockIdx.y * WG, i = r0 < m.end[0] ? 0 : r0 < m.end[1] ? 1 : 2, r = r0 - (i ? m.end[i - 1] : 0), rw = K / 64 * 9;
    const uint32_t *w = (const uint32_t *)m.w[i] + (size_t)r * rw + threadIdx.x * rw;
    const SCALAR_MEM uint32_t *a = (const SCALAR_MEM uint32_t *)(uintptr_t)(A + (size_t)blockIdx.x * (K / 32) * L);
    float acc[T] = {};
    auto block = [&](const uint32_t (&x)[4], uint32_t scale, const SCALAR_MEM uint32_t *p) {
        int s[T]; const float d = (float)as<h2>(scale).x;
#pragma unroll
        for (int t = 0; t < T; t++) s[t] = (int)p[t];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t q = (k < 4 ? x[k] : x[k - 4] >> 4) & 0x0f0f0f0fu;
#pragma unroll
            for (int t = 0; t < T; t++) s[t] = __builtin_amdgcn_sudot4(false, q, true, p[(1 + k) * T + t], s[t], false);
        }
#pragma unroll
        for (int t = 0; t < T; t++) acc[t] = fmaf(d, (float)s[t] * as<float>((uint32_t)p[9 * T + t]), acc[t]);
    };
    for (int k = 0; k < K / 64; k++, w += 9, a += 2 * L) {
        const u4 p = *(const u4u *)w, q = *(const u4u *)(w + 4); const uint32_t z = w[8];
        block({ __builtin_amdgcn_alignbit(p.y, p.x, 16), __builtin_amdgcn_alignbit(p.z, p.y, 16), __builtin_amdgcn_alignbit(p.w, p.z, 16), __builtin_amdgcn_alignbit(q.x, p.w, 16) }, p.x, a);
        block({ q.y, q.z, q.w, z }, q.x >> 16, a + L);
    }
    for (int t = 0; t < T; t++) m.y[i][((size_t)blockIdx.x * T + t) * m.ld[i] + r + threadIdx.x] = acc[t];
}

/* One token, by teams as in k_team: wave j owns a slice of the inputs, 128 of them (72 bytes per row) are fetched while
 * the 128 before are used */
template <int C> KERNEL(C * 64) void k_team4(Mats m, int K, const uint32_t *A) {
    constexpr int L = q4_lines(1) * 16; __shared__ float part[2][64][C];
    struct Chunk { u4 a, b, c, d; u2 e; }; auto load = [](const uint32_t *p) -> Chunk { return { *(const u4u *)p, *(const u4u *)(p + 4), *(const u4u *)(p + 8), *(const u4u *)(p + 12), *(const u2u *)(p + 16) }; };
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), g = blockIdx.x, NG = gridDim.x, rw = K / 64 * 9, U = K / 128 / C;
    const SCALAR_MEM uint32_t *a = (const SCALAR_MEM uint32_t *)(uintptr_t)(A + wv * U * 4 * L);
    auto half64 = [](const u4 p, const u4 q, uint32_t z, const SCALAR_MEM uint32_t *a) {     /* two blocks of 32 inputs in 9 words */
        const uint32_t x[4] = { __builtin_amdgcn_alignbit(p.y, p.x, 16), __builtin_amdgcn_alignbit(p.z, p.y, 16), __builtin_amdgcn_alignbit(p.w, p.z, 16), __builtin_amdgcn_alignbit(q.x, p.w, 16) }, y[4] = { q.y, q.z, q.w, z };
        int s = (int)a[0], t = (int)a[L];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            s = __builtin_amdgcn_sudot4(false, (k < 4 ? x[k] : x[k - 4] >> 4) & 0x0f0f0f0fu, true, a[1 + k], s, false);
            t = __builtin_amdgcn_sudot4(false, (k < 4 ? y[k] : y[k - 4] >> 4) & 0x0f0f0f0fu, true, a[L + 1 + k], t, false);
        }
        return (float)as<h2>(p.x).x * (float)s * as<float>((uint32_t)a[9]) + (float)as<h2>(q.x).y * (float)t * as<float>((uint32_t)a[L + 9]);
    };
    for (int i = 0; i < 3; i++) {
        const int before = i ? m.end[i - 1] / 64 : 0, blocks = m.end[i] / 64 - before, b0 = (g + NG - before % NG) % NG, n = (blocks - b0 + NG - 1) / NG; if (blocks <= 0 || n <= 0) continue;
        const uint32_t *w = (const uint32_t *)m.w[i] + ((size_t)b0 * 64 + lane) * rw + wv * U * 18; const size_t step = (size_t)NG * 64 * rw; float *y = m.y[i] + b0 * 64 + lane;
        Chunk c = load(w);
        for (int r = 0; r < n; r++, w += step, y += NG * 64) {
            float acc = 0;
            for (int u = 0; u < U; u++) {
                Chunk d; if (u + 1 < U) d = load(w + (u + 1) * 18); else if (r + 1 < n) d = load(w + step); else d = c;
                acc += half64(c.a, c.b, c.c.x, a + u * 4 * L);
                acc += half64(u4{ c.c.y, c.c.z, c.c.w, c.d.x }, u4{ c.d.y, c.d.z, c.d.w, c.e.x }, c.e.y, a + (u * 4 + 2) * L);
                c = d;
            }
            part[r & 1][lane][wv] = acc; __syncthreads();
            if (wv == 0) { float s = 0; for (int j = 0; j < C; j++) s += part[r & 1][lane][j]; *y = s; }
        }
        __syncthreads();
    }
}

/* decay and write gates of the delta net from the normalized input; 16 of the 2*HV rows per wave */
KERNEL(64) void k_gates(const float *y, const float *alpha, const float *beta, const float *dt, const float *a, float *rows) {
    const int n = blockIdx.x, g = blockIdx.y, lane = threadIdx.x;
    f4 v[E / 256]; for (int m = 0; m < E / 256; m++) v[m] = *(const f4u *)(y + (size_t)n * E + m * 256 + lane * 4);
    for (int r = 0; r < 16; r++) {
        const int row = g * 16 + r, h = row % HV; const float *w = (row < HV ? alpha : beta) + (size_t)h * E + lane * 4;
        float s = 0;
#pragma unroll
        for (int m = 0; m < E / 256; m++) { f4 q = *(const f4u *)(w + m * 256); s = fmaf(q.x, v[m].x, s); s = fmaf(q.y, v[m].y, s); s = fmaf(q.z, v[m].z, s); s = fmaf(q.w, v[m].w, s); }
        s = wsum(s);
        if (lane != r) continue;
        float out;
        if (row < HV) { const float z = s + dt[h]; out = expf((z > 20.0f ? z : log1pf(expf(z))) * a[h]); } else out = sigmoid(s);
        rows[(size_t)n * RS + CC + 2 * h + (row >= HV)] = out;
    }
}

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

/* per-head RMS norm, SiLU gate, head order of the folded weight, transform and Q8 */
KERNEL(HWG) void k_gdn_out(int T, const float *o, const float *z, const float *w, float eps, const uint16_t *sign, uint32_t *A) {
    const int b = blockIdx.x * HB + (threadIdx.x >> 6), n = blockIdx.y, lane = threadIdx.x & 63, p = b * 8 + (lane >> 3), src = (p % (HV / HK)) * HK + p / (HV / HK), d0 = (lane & 7) * 16;
    float v[16], g[16], q[16]; ld16(o + (size_t)n * DI + src * S + d0, v); ld16(z + (size_t)n * DI + src * S + d0, g); ld16(w + d0, q);
    float s = 0; for (int i = 0; i < 16; i++) s = fmaf(v[i], v[i], s);
    s += xl<1>(s); s += xl<2>(s); s += xl<4>(s);
    const float k = 1.0f / sqrtf(s / S + eps);
    for (int i = 0; i < 16; i++) v[i] = v[i] * k * q[i] * silu(g[i]);
    __shared__ Mix mix; put<true>(v, lane, sign, A, DI, n, T, b, mix);
}
template <bool HAD> KERNEL(HWG) void k_ffn_act(int T, int K, const float *g, const float *u, const uint16_t *sign, uint32_t *A) {
    const int b = blockIdx.x * HB + (threadIdx.x >> 6), n = blockIdx.y, lane = threadIdx.x & 63; const size_t i0 = (size_t)n * K + b * 1024 + lane * 16;
    float v[16], q[16]; ld16(g + i0, v); ld16(u + i0, q);
    for (int i = 0; i < 16; i++) v[i] = silu(v[i]) * q[i];
    __shared__ Mix mix; put<HAD>(v, lane, sign, A, K, n, T, b, mix);
}
template <bool HAD> KERNEL(HWG) void k_attn_out(int T, const float *o, const float *qg, const uint16_t *sign, uint32_t *A) {
    const int b = blockIdx.x * HB + (threadIdx.x >> 6), n = blockIdx.y, lane = threadIdx.x & 63, i0 = b * 1024 + lane * 16;
    float v[16], g[16]; ld16(o + (size_t)n * H * D + i0, v); ld16(qg + (size_t)n * 2 * H * D + (i0 / D) * 2 * D + D + i0 % D, g);
    for (int i = 0; i < 16; i++) v[i] *= sigmoid(g[i]);
    __shared__ Mix mix; put<HAD>(v, lane, sign, A, H * D, n, T, b, mix);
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
            const h2 v = { vp[(size_t)i * HKV * D], i + 1 < np ? vp[(size_t)(i + 1) * HKV * D] : (half)0 };
#pragma unroll
            for (int c = 0; c < NC; c++) acc[c] = __builtin_amdgcn_fdot2(v, as<h2>(wt[i / 2][c]), acc[c], false);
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

/* ------------------------------------------------------------------------------------------------
 * 3. Host side
 * ---------------------------------------------------------------------------------------------- */
static constexpr int PEND = AMD_MAX_PEND;
static constexpr int HROWS = 24, HSPARE = 2;     /* rows of small-batch history per layer; the recurrence reads two rows ahead */
static constexpr int MROWS = 24;                 /* hidden states kept for the draft layer */
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct amd_engine {
    amd_model m; int nmax = 0, ncu = 8; hipStream_t q = nullptr; bool registered = false; const uint8_t *dev = nullptr; double huge = 0;
    uint16_t *sg_e = nullptr, *sg_i = nullptr, *sg_f = nullptr;
    int *tok = nullptr, *mtok = nullptr; float *rot = nullptr, *mrot = nullptr, *logits = nullptr;     /* host visible */
    float *x = nullptr, *y = nullptr, *res = nullptr, *raw = nullptr, *rows = nullptr, *z = nullptr, *o = nullptr, *g = nullptr, *u = nullptr, *hid = nullptr;
    uint32_t *A = nullptr, *B = nullptr, *qs = nullptr;
    std::vector<void *> dmem, hmem;
    bool prof = false; double t_last = 0; struct P { const char *k; double t; long n; }; std::vector<P> ps;
    void (*trace)(void *, const char *, int, const float *, int, int, int) = nullptr; void *trace_arg = nullptr;

    template <class V> V *at(V *p) const { return p ? (V *)(dev + ((const uint8_t *)p - (const uint8_t *)m.map)) : nullptr; }
    template <class V> bool dalloc(V *&p, size_t n) { void *v = nullptr; if (hipMalloc(&v, n * sizeof(V)) != hipSuccess) return false; dmem.push_back(v); p = (V *)v; return true; }
    template <class V> bool halloc(V *&p, size_t n) { void *v = nullptr; if (hipHostMalloc(&v, n * sizeof(V), 0) != hipSuccess) return false; hmem.push_back(v); p = (V *)v; return true; }
    bool wait() { return hipStreamSynchronize(q) == hipSuccess; }
    void tick(const char *k) {
        if (!prof) return;
        wait(); const double t = now(); size_t i = 0;
        while (i < ps.size() && strcmp(ps[i].k, k)) i++;
        if (i == ps.size()) ps.push_back({ k, 0, 0 });
        ps[i].t += t - t_last; ps[i].n++; t_last = t;
    }
    void see(const char *k, int l, const float *p, int n, int cols, int stride) { if (trace) { wait(); trace(trace_arg, k, l, p, n, cols, stride); } }
};
struct amd_state {
    amd_engine *e; int ctx = 0, cap = 0, pos = 0;
    int h = KC - 1, pend = 0;                    /* next history row; tokens at the end of the history that M does not hold yet */
    float *M[AMD_MAX_LAYERS]{}, *raw[AMD_MAX_LAYERS]{}, *rows[AMD_MAX_LAYERS]{}; half *k[AMD_MAX_LAYERS]{}, *v[AMD_MAX_LAYERS]{};
    /* draft layer: row i of its cache holds token i+1 with the hidden state of token i. mpos rows are valid;
     * mh = hidden states from position mbase on */
    float *mh = nullptr; int mbase = 0, mpos = 0, mnext = -1; std::vector<int32_t> toks;
};
#define RUN(e, name, gx, gy, wg, ...) do { name<<<dim3(gx, gy), dim3(wg), 0, (e)->q>>>(__VA_ARGS__); (e)->tick(#name); } while (0)

/* Tokens per tile of the quantized input for a matrix with K inputs. The plain loops exist for 1, 2, 4, 8 and 16
 * tokens (Q4_0 rows, HAD = false: up to 8) */
template <bool HAD> static int tile_size(int n, int K) { return HAD && by_team(n, K) ? n : n == 1 ? 1 : n == 2 ? 2 : n <= 4 ? 4 : n <= 8 || !HAD ? 8 : 16; }
template <int T> static void team(amd_engine *e, const Mats &m, int K, const uint32_t *A) {
    constexpr int NB = T <= E / 1024 ? 8 : 4, C1 = E / 128 / NB, C2 = DI / 128 / NB;
    if (K == E) k_team<T, C1, NB><<<e->ncu, C1 * 64, 0, e->q>>>(m, K, A); else if constexpr (by_team(T, DI)) k_team<T, C2, NB><<<e->ncu, C2 * 64, 0, e->q>>>(m, K, A);
}
template <bool HAD> static void gemm(amd_engine *e, const char *what, int n, const uint32_t *A, std::initializer_list<const amd_mat *> ms, std::initializer_list<float *> ys, int rows = 0) {
    Mats m{}; int end = 0, i = 0; const int K = (*ms.begin())->in, T = tile_size<HAD>(n, K), tiles = (n + T - 1) / T;
    for (const amd_mat *a : ms) { m.w[i] = e->at((const uint8_t *)a->w); m.y[i] = ys.begin()[i]; m.ld[i] = a->out; m.end[i] = end += rows ? rows : a->out; i++; }
    for (; i < 3; i++) m.end[i] = end;
    if (HAD && by_team(n, K)) {
        switch (n) { case 1: team<1>(e, m, K, A); break; case 2: team<2>(e, m, K, A); break; case 3: team<3>(e, m, K, A); break; case 4: team<4>(e, m, K, A); break; case 5: team<5>(e, m, K, A); break; case 6: team<6>(e, m, K, A); break; case 7: team<7>(e, m, K, A); break; case 8: team<8>(e, m, K, A); }
        e->tick(what); return;
    }
    if (!HAD && n == 1) {
        if (K % E == 0) k_team4<E / 1024><<<e->ncu, E / 16, 0, e->q>>>(m, K, A); else if (K == DI) k_team4<DI / 1024><<<e->ncu, DI / 16, 0, e->q>>>(m, K, A); else k_team4<8><<<e->ncu, 8 * 64, 0, e->q>>>(m, K, A);
        e->tick(what); return;
    }
#define CASE(t, wg) case t: if constexpr (HAD) k_gemm<t, wg><<<dim3(tiles, end / wg), dim3(wg), 0, e->q>>>(m, K, A); else k_gemm4<t, wg><<<dim3(tiles, end / wg), dim3(wg), 0, e->q>>>(m, K, A); break
    switch (T) { CASE(1, 128); CASE(2, 128); CASE(4, 128); CASE(8, 128); default: if constexpr (HAD) k_gemm<16, 256><<<dim3(tiles, end / 256), dim3(256), 0, e->q>>>(m, K, A); }
#undef CASE
    e->tick(what);
}

/* Rebuilds the page cache of the mapped file from 2 MB pages, in place. With 4 KB pages the GPU spends most of its
 * time on address translation: products run 2 to 3 times slower. Returns the share of the file that is huge. */
static double huge_pages(const void *map, size_t len) {
    constexpr size_t P = 2 << 20; const uintptr_t a = ((uintptr_t)map + P - 1) & ~(P - 1), b = ((uintptr_t)map + len) & ~(P - 1); size_t ok = 0;
    for (uintptr_t p = a; p < b; p += P) ok += madvise((void *)p, P, MADV_COLLAPSE) == 0;
    return b > a ? (double)ok * P / (b - a) : 0;
}

amd_engine *amd_open(const amd_model *m, int max_batch, char *err, size_t cap) {
    auto fail = [&](amd_engine *e, const char *msg) -> amd_engine * { snprintf(err, cap, "AMD backend: %s", msg); amd_close(e); return nullptr; };
    if (m->n_embd != E || m->head_dim != D || m->rope_dim != 2 * RD2 || m->n_head != H || m->n_kv_head != HKV || m->k_heads != HK || m->v_heads != HV || m->d_state != S || m->conv_k != KC ||
        m->had_block != HAD_N || m->n_ff % HAD_N || m->n_vocab % 256 || m->n_layer >= AMD_MAX_LAYERS) return fail(nullptr, "this build is for a model of another size");
    int nd = 0; if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) return fail(nullptr, "no HIP device");
    amd_engine *e = new amd_engine; e->m = *m; e->nmax = std::max(16, (max_batch + 15) / 16 * 16);
    if (hipStreamCreate(&e->q) != hipSuccess) return fail(e, "cannot create a stream");
    if (hipDeviceGetAttribute(&e->ncu, hipDeviceAttributeMultiprocessorCount, 0) != hipSuccess || e->ncu < 1) return fail(e, "cannot read the number of compute units");
    e->ncu *= 2;                                 /* on RDNA the driver counts pairs, and these kernels are built for single units */
    void *d = nullptr; e->huge = getenv("AMD_NOHUGE") ? 0 : huge_pages(m->map, m->map_len);
    if (hipHostRegister((void *)m->map, m->map_len, getenv("AMD_REG") ? atoi(getenv("AMD_REG")) : hipExtHostRegisterCoarseGrained) != hipSuccess) return fail(e, "cannot map the model file for the GPU");
    e->registered = true;
    if (hipHostGetDevicePointer(&d, (void *)m->map, 0) != hipSuccess) return fail(e, "no device address for the model file");
    e->dev = (const uint8_t *)d;
    const size_t N = e->nmax, F = m->n_ff, W = tile_lines(16) * 16;
    bool ok = e->halloc(e->sg_e, E / 16) && e->halloc(e->sg_i, DI / 16) && e->halloc(e->sg_f, F / 16) && e->halloc(e->tok, N) && e->halloc(e->mtok, N) && e->halloc(e->rot, N * RD2 * 2) && e->halloc(e->mrot, N * RD2 * 2)
        && e->halloc(e->logits, (size_t)16 * m->n_vocab)
        && e->dalloc(e->x, N * E) && e->dalloc(e->y, N * E) && e->dalloc(e->res, N * E) && e->dalloc(e->raw, N * std::max(CC, 2 * H * D)) && e->dalloc(e->rows, (N + HSPARE) * RS) && e->dalloc(e->z, N * DI)
        && e->dalloc(e->o, std::max<size_t>(N, 2 * PEND) * DI) && e->dalloc(e->g, N * F) && e->dalloc(e->u, N * F) && e->dalloc(e->hid, (N + 1) * E)
        && e->dalloc(e->A, (N / 16 * (E / 128) + 4) * W * 2) && e->dalloc(e->B, (N / 16 * (std::max<size_t>(F, DI) / 128) + 4) * W * 2) && e->dalloc(e->qs, (size_t)HKV * N * (D / 2) * 16);
    if (!ok) return fail(e, "out of memory");
    auto bits = [](uint16_t *o, const int8_t *s, int n) { for (int i = 0; i < n; i += 16) { unsigned b = 0; for (int j = 0; j < 16; j++) b |= (unsigned)(s[i + j] < 0) << j; o[i / 16] = (uint16_t)b; } };
    bits(e->sg_e, m->sign_embd, E); bits(e->sg_i, m->sign_inner, DI); bits(e->sg_f, m->sign_ff, (int)F);
    return e;
}
void amd_close(amd_engine *e) {
    if (!e) return;
    if (e->q) { e->wait(); (void)hipStreamDestroy(e->q); }
    for (void *p : e->dmem) (void)hipFree(p);
    for (void *p : e->hmem) (void)hipHostFree(p);
    if (e->registered) (void)hipHostUnregister((void *)e->m.map);
    delete e;
}
int amd_max_batch(const amd_engine *e) { return e->nmax; }
const float *amd_logits(const amd_engine *e) { return e->logits; }

static bool has_kv(const amd_model &m, int l) { return l < m.n_layer ? m.layer[l].attn : l == m.n_layer && m.mtp; }
static bool grow_kv(amd_state *s, int need) {
    if (need > s->ctx) return false;
    if (need <= s->cap) return true;
    int cap = std::max(s->cap, 2048); while (cap < need) cap *= 2;
    cap = std::min(cap, s->ctx); const size_t row = (size_t)HKV * D * sizeof(half);
    for (int l = 0; l <= s->e->m.n_layer; l++) if (has_kv(s->e->m, l)) for (half **p : { &s->k[l], &s->v[l] }) {
        half *n = nullptr; if (hipMalloc(&n, cap * row) != hipSuccess) return false;
        if (*p) { if (s->pos && hipMemcpy(n, *p, s->pos * row, hipMemcpyDeviceToDevice) != hipSuccess) return false; (void)hipFree(*p); }
        *p = n;
    }
    s->cap = cap; return true;
}
void amd_state_reset(amd_state *s) {
    s->pos = 0; s->h = KC - 1; s->pend = 0; s->mbase = s->mpos = 0; s->toks.clear();
    for (int l = 0; l < s->e->m.n_layer; l++) if (s->M[l]) { (void)hipMemsetAsync(s->M[l], 0, (size_t)HV * S * S * 4, s->e->q); (void)hipMemsetAsync(s->raw[l], 0, (size_t)(KC - 1) * CC * 4, s->e->q); }
    s->e->wait();
}
amd_state *amd_state_new(amd_engine *e, int ctx) {
    amd_state *s = new amd_state; s->e = e; s->ctx = ctx; bool ok = hipMalloc(&s->mh, (size_t)MROWS * E * 4) == hipSuccess;
    for (int l = 0; l < e->m.n_layer && ok; l++) if (!e->m.layer[l].attn)
        ok = hipMalloc(&s->M[l], (size_t)HV * S * S * 4) == hipSuccess && hipMalloc(&s->raw[l], (size_t)HROWS * CC * 4) == hipSuccess && hipMalloc(&s->rows[l], (size_t)(HROWS + HSPARE) * RS * 4) == hipSuccess;
    if (!ok || !grow_kv(s, std::min(ctx, 2048))) { amd_state_free(s); return nullptr; }
    amd_state_reset(s); return s;
}
void amd_state_free(amd_state *s) {
    if (!s) return;
    if (s->mh) (void)hipFree(s->mh);
    for (int l = 0; l < AMD_MAX_LAYERS; l++) for (void *p : { (void *)s->M[l], (void *)s->raw[l], (void *)s->rows[l], (void *)s->k[l], (void *)s->v[l] }) if (p) (void)hipFree(p);
    delete s;
}
int amd_state_pos(const amd_state *s) { return s->pos; }
int amd_undoable(const amd_state *s) { return s->pend; }
int amd_rollback(amd_state *s, int pos) {
    const int back = s->pos - pos; if (back < 0 || back > s->pend) return -1;
    s->pos = pos; s->h -= back; s->pend -= back; s->toks.resize(pos); s->mpos = std::min(s->mpos, std::max(0, pos - 1)); return 0;
}

static void rope(const amd_engine *e, float *r, int pos, int n) {
    for (int t = 0; t < n; t++) for (int j = 0; j < RD2; j++) { const double a = (pos + t) * pow(e->m.rope_base, -2.0 * j / (2 * RD2)); r[(t * RD2 + j) * 2] = (float)cos(a); r[(t * RD2 + j) * 2 + 1] = (float)sin(a); }
}
/* softmax attention: quantized input in A, output in res */
template <bool HAD> static void attention(amd_engine *e, amd_state *s, const amd_layer &L, int l, int n, int pos, const float *rot, bool cache_only = false) {
    const int T = tile_size<HAD>(n, H * D), TT = 2, at = (n + TT - 1) / TT;
    if (cache_only) gemm<HAD>(e, "gemm k+v", n, e->A, { &L.k, &L.v }, { e->y, e->z }); else gemm<HAD>(e, "gemm q+k+v", n, e->A, { &L.q, &L.k, &L.v }, { e->raw, e->y, e->z });
    RUN(e, k_qk, (cache_only ? 0 : H) + 2 * HKV, n, 64, e->raw, e->y, e->z, e->at(L.qnorm), e->at(L.knorm), e->m.eps, rot, s->k[l], s->v[l], e->qs, pos, TT, at, cache_only ? H : 0);
    if (cache_only) return;
    RUN(e, k_attn<2>, HKV, at, 256, e->qs, s->k[l], s->v[l], e->o, pos, n, at);
    e->see("attn_pregate", l, e->o, n, H * D, H * D);
    RUN(e, k_attn_out<HAD>, H * D / HAD_N, n, HWG, T, e->o, e->raw, e->sg_i, e->B);
    gemm<HAD>(e, "gemm out", n, e->B, { &L.o }, { e->res });
}
template <bool HAD> static void ffn(amd_engine *e, const amd_layer &L, int n) {
    gemm<HAD>(e, "gemm ffn in", n, e->A, { &L.gate, &L.up }, { e->g, e->u });
    RUN(e, k_ffn_act<HAD>, e->m.n_ff / HAD_N, n, HWG, tile_size<HAD>(n, e->m.n_ff), e->m.n_ff, e->g, e->u, e->sg_f, e->B);
    gemm<HAD>(e, "gemm ffn out", n, e->B, { &L.down }, { e->res });
}

/* One pass over at most nmax tokens; leaves the residual stream in x and the last layer's output in res.
 * Up to 8 tokens: their recurrent inputs stay in the history and the delta-net state is brought up to date
 * lazily, a few tokens behind, so taking tokens back only moves two integers. More tokens: state written at once. */
static void pass(amd_engine *e, amd_state *s, int n) {
    const amd_model &m = e->m; const int T = tile_size<true>(n, E); const bool small = n <= PEND;
    const int h0 = s->h, pend = s->pend; const bool compact = small && h0 + T > HROWS, settle = pend && (!small || pend + n > PEND);
    const int h = compact ? KC - 1 + pend : h0; const float *res = nullptr;
    RUN(e, k_embed, E / HAD_N, n, HWG, e->tok, e->at((const uint8_t *)m.embd), e->sg_e, e->x);
    e->see("model.input_embed", -1, e->x, n, E, E);
    for (int l = 0; l < m.n_layer; l++) {
        const amd_layer &L = m.layer[l];
        RUN(e, k_prep<true>, n, 1, E / 16, T, e->x, res, e->at(L.norm), m.eps, e->sg_e, L.attn ? nullptr : e->y, e->A, E, 0);
        if (l) e->see("l_out", l - 1, e->x, n, E, E);
        if (!L.attn) {
            e->see("attn_norm", l, e->y, n, E, E);
            if (compact) RUN(e, k_compact, RS / 64, 1, 64, s->raw[l], s->rows[l], h0 - pend - (KC - 1), KC - 1 + pend, KC - 1 + pend);
            float *raw = small ? s->raw[l] + (size_t)h * CC : e->raw, *rows = small ? s->rows[l] + (size_t)h * RS : e->rows, *old = s->rows[l] + (size_t)(h - pend) * RS, *o = e->o;
            gemm<true>(e, "gemm qkv+z", n, e->A, { &L.qkv, &L.z }, { raw, e->z });
            RUN(e, k_gates, n, 2 * HV / 16, 64, e->y, e->at(L.alpha), e->at(L.beta), e->at(L.dt), e->at(L.a), rows);
            RUN(e, k_conv, CC / S, 1, 64, s->raw[l] + (size_t)(h - (KC - 1)) * CC, raw, rows, small ? nullptr : s->raw[l], e->at(L.conv), m.eps, n);
            if (small) { RUN(e, k_recur, S / 64, HV, 64, s->M[l], old, o, pend, n, settle ? 1 : 0); o += (size_t)pend * DI; }
            else {
                if (settle) RUN(e, k_recur, S / 64, HV, 64, s->M[l], old, o, pend, 0, 1);
                RUN(e, k_recur, S / 64, HV, 64, s->M[l], rows, o, 0, n, 2);
            }
            e->see("linear_attn_qkv_mixed", l, raw, n, CC, CC); e->see("z", l, e->z, n, DI, DI); e->see("rows", l, rows, n, CC + 2 * HV, RS); e->see("attn_output", l, o, n, DI, DI);
            RUN(e, k_gdn_out, DI / HAD_N, n, HWG, tile_size<true>(n, DI), o, e->z, e->at(L.onorm), m.eps, e->sg_i, e->B);
            gemm<true>(e, "gemm out", n, e->B, { &L.out }, { e->res });
            e->see("linear_attn_out", l, e->res, n, E, E);
        } else { attention<true>(e, s, L, l, n, s->pos, e->rot); e->see("attn_output", l, e->res, n, E, E); }
        RUN(e, k_prep<true>, n, 1, E / 16, T, e->x, e->res, e->at(L.ffn_norm), m.eps, e->sg_e, e->trace ? e->y : nullptr, e->A, E, 0);
        e->see("attn_residual", l, e->x, n, E, E); e->see("attn_post_norm", l, e->y, n, E, E);
        ffn<true>(e, L, n); res = e->res;
        e->see("ffn_out", l, e->res, n, E, E);
    }
    if (small) { s->h = h + n; s->pend = settle ? n : pend + n; } else { s->h = KC - 1; s->pend = 0; }
}

/* Draft layer over n rows starting at cache row p0: tokens in mtok, hidden states in hid. Leaves the logits of
 * the last row's first `vocab` tokens in logits and its own hidden state in e->hid; or only fills the cache. */
static void draft_pass(amd_engine *e, amd_state *s, const float *hid, int p0, int n, int vocab) {
    const amd_model &m = e->m; const amd_layer &L = m.layer[m.n_layer]; const int T = tile_size<false>(n, 2 * E), fill = vocab ? n - 1 : n;
    rope(e, e->mrot, p0, n);
    RUN(e, k_embed, E / HAD_N, n, HWG, e->mtok, e->at((const uint8_t *)m.embd), e->sg_e, e->y);
    RUN(e, k_prep<false>, n, 1, E / 16, T, e->y, nullptr, e->at(m.mtp_enorm), m.eps, nullptr, nullptr, e->A, 2 * E, 0);
    RUN(e, k_prep<false>, n, 1, E / 16, T, (float *)hid, nullptr, e->at(m.mtp_hnorm), m.eps, nullptr, nullptr, e->A, 2 * E, E / 1024);
    gemm<false>(e, "draft gemm in", n, e->A, { &m.mtp_proj }, { e->x });
    if (fill) {                                  /* rows that only need keys and values */
        RUN(e, k_prep<false>, fill, 1, E / 16, tile_size<false>(fill, E), e->x, nullptr, e->at(L.norm), m.eps, nullptr, nullptr, e->A, E, 0);
        attention<false>(e, s, L, m.n_layer, fill, p0, e->mrot, true);
    }
    if (!vocab) return;
    float *x = e->x + (size_t)fill * E;
    RUN(e, k_prep<false>, 1, 1, E / 16, 1, x, nullptr, e->at(L.norm), m.eps, nullptr, nullptr, e->A, E, 0);
    attention<false>(e, s, L, m.n_layer, 1, p0 + fill, e->mrot + (size_t)fill * RD2 * 2);
    RUN(e, k_prep<false>, 1, 1, E / 16, 1, x, e->res, e->at(L.ffn_norm), m.eps, nullptr, nullptr, e->A, E, 0);
    ffn<false>(e, L, 1);
    RUN(e, k_prep<true>, 1, 1, E / 16, 1, x, e->res, e->at(m.mtp_norm), m.eps, e->sg_e, e->hid, e->A, E, 0);
    gemm<true>(e, "draft gemm head", 1, e->A, { &m.head }, { e->logits }, vocab);
}
/* brings the draft layer's cache up to row pos-2 and leaves the last hidden state alone in mh */
static void draft_settle(amd_engine *e, amd_state *s) {
    const int n = s->pos - 1 - s->mpos;
    if (n > 0) { e->wait(); for (int i = 0; i < n; i++) e->mtok[i] = s->toks[s->mpos + 1 + i]; draft_pass(e, s, s->mh + (size_t)(s->mpos - s->mbase) * E, s->mpos, n, 0); s->mpos += n; }
    const int r = s->pos - 1 - s->mbase; if (r > 0) { (void)hipMemcpyAsync(s->mh, s->mh + (size_t)r * E, E * 4, hipMemcpyDeviceToDevice, e->q); s->mbase += r; }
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
int amd_draft(amd_engine *e, amd_state *s, int32_t next, int k, int vocab, float p_min, int32_t *out, float *prob) {
    if (!e->m.mtp || s->pos < 1 || s->mpos < s->mbase || !grow_kv(s, std::min(s->ctx, s->pos + k))) return 0;
    k = std::min(k, s->ctx - s->pos + 1); vocab = vocab <= 0 ? e->m.n_vocab : std::min(e->m.n_vocab, (vocab + 255) / 256 * 256);
    if (s->pos - s->mpos > 8) draft_settle(e, s);
    int p0 = s->mpos, n = s->pos - p0, cnt = 0; const float *hid = s->mh + (size_t)(p0 - s->mbase) * E;
    for (int i = 0; i < n - 1; i++) e->mtok[i] = s->toks[p0 + 1 + i];
    e->mtok[n - 1] = next;
    while (cnt < k) {
        if (e->prof) { e->wait(); e->t_last = now(); }
        draft_pass(e, s, hid, p0, n, vocab); if (!e->wait()) break;
        const int best = argmax(e->logits, vocab); const float p = p_min > 0 || prob ? softmax_at(e->logits, vocab, best) : 1;
        if (cnt == 0) s->mpos = s->pos;
        if (p < p_min) break;
        if (prob) prob[cnt] = p;
        out[cnt++] = best; e->mtok[0] = best; p0 += n; n = 1; hid = e->hid;
    }
    s->mnext = next; return cnt;
}
int amd_forward(amd_engine *e, amd_state *s, const int32_t *tok, int n, float *logits, int n_logits) {
    if (n < 1 || !grow_kv(s, s->pos + n)) return -1;
    const amd_model &m = e->m; n_logits = std::min(n_logits, n); if (!logits && n_logits > 16) return -1;
    if (e->prof) { e->wait(); e->t_last = now(); }
    if (m.mtp && s->mpos == s->pos && s->pos && tok[0] != s->mnext) s->mpos--;          /* the guess that filled the last row was not taken */
    for (int i = 0; i < n;) {
        const int c = std::min(n - i, e->nmax), nl = std::max(0, i + c - (n - n_logits)), p = s->pos, T = tile_size<true>(c, E); const bool small = c <= PEND;
        if (m.mtp && p && (!small || p + c - s->mbase > MROWS)) draft_settle(e, s);
        memcpy(e->tok, tok + i, c * sizeof *tok); rope(e, e->rot, p, c);
        pass(e, s, c); s->pos += c; s->toks.insert(s->toks.end(), tok + i, tok + i + c);
        float *res = e->res;
        if (m.mtp) {                             /* final norm of every token, for the draft layer */
            float *h = small ? s->mh + (size_t)(p - s->mbase) * E : e->hid + E;
            RUN(e, k_prep<true>, c, 1, E / 16, T, e->x, res, e->at(m.out_norm), m.eps, e->sg_e, h, nullptr, E, 0); res = nullptr;
        }
        for (int t = c - nl; t < c; t += 16) {
            const int k = std::min(16, c - t);
            RUN(e, k_prep<true>, k, 1, E / 16, tile_size<true>(k, E), e->x + (size_t)t * E, res ? res + (size_t)t * E : nullptr, e->at(m.out_norm), m.eps, e->sg_e, e->trace ? e->y : nullptr, e->A, E, 0);
            e->see("result_norm", t, e->y, k, E, E);
            gemm<true>(e, "gemm head", k, e->A, { &m.head }, { e->logits });
            if (!e->wait()) return -1;
            if (logits) memcpy(logits + (size_t)(i + t - (n - n_logits)) * m.n_vocab, e->logits, (size_t)k * m.n_vocab * sizeof(float));
        }
        if (m.mtp && !small) {                   /* fill the draft layer's cache while the hidden states are here */
            const int from = p ? p - 1 : 0, rows = s->pos - 1 - from; e->wait();
            if (p) (void)hipMemcpyAsync(e->hid, s->mh, E * 4, hipMemcpyDeviceToDevice, e->q);
            for (int j = 0; j < rows; j++) e->mtok[j] = s->toks[from + 1 + j];
            draft_pass(e, s, e->hid + (p ? 0 : E), from, rows, 0);
            (void)hipMemcpyAsync(s->mh, e->hid + (size_t)c * E, E * 4, hipMemcpyDeviceToDevice, e->q); s->mbase = s->mpos = s->pos - 1;
        }
        if (!e->wait()) return -1;
        i += c;
    }
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * 4. Stand-alone program
 * ---------------------------------------------------------------------------------------------- */
#ifdef AMD_MAIN
#include <fcntl.h>
#include <map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

struct Gguf {
    const uint8_t *map = nullptr; size_t len = 0, p = 0; struct T { uint32_t type; std::vector<uint64_t> dim; const void *data; }; std::map<std::string, T> t; std::map<std::string, double> num; std::vector<int64_t> widths, signs; std::vector<std::string> vocab;
    template <class V> V rd() { V v; memcpy(&v, map + p, sizeof v); p += sizeof v; return v; }
    std::string str() { uint64_t n = rd<uint64_t>(); std::string s((const char *)map + p, n); p += n; return s; }
    double scalar(uint32_t ty) {
        switch (ty) { case 0: return rd<uint8_t>(); case 1: return rd<int8_t>(); case 2: return rd<uint16_t>(); case 3: return rd<int16_t>(); case 4: return rd<uint32_t>(); case 5: return rd<int32_t>();
        case 6: return rd<float>(); case 7: return rd<uint8_t>(); case 10: return (double)rd<uint64_t>(); case 11: return (double)rd<int64_t>(); case 12: return rd<double>(); }
        fprintf(stderr, "bad GGUF value type %u\n", ty); exit(1);
    }
    bool open(const char *path) {
        int fd = ::open(path, O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { perror(path); return false; }
        len = st.st_size; void *v = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0); close(fd); if (v == MAP_FAILED) { perror("mmap"); return false; }
        map = (const uint8_t *)v; if (memcmp(map, "GGUF", 4)) { fprintf(stderr, "%s: not a GGUF file\n", path); return false; }
        p = 8; const uint64_t nt = rd<uint64_t>(), nk = rd<uint64_t>();
        for (uint64_t i = 0; i < nk; i++) {
            const std::string k = str(); const uint32_t ty = rd<uint32_t>();
            if (ty == 8) { str(); continue; }
            if (ty != 9) { num[k] = scalar(ty); continue; }
            const uint32_t et = rd<uint32_t>(); const uint64_t n = rd<uint64_t>(); auto *dst = k == "prism.hadamard.sign_widths" ? &widths : k == "prism.hadamard.sign_values" ? &signs : nullptr;
            for (uint64_t j = 0; j < n; j++) if (et == 8) { if (k == "tokenizer.ggml.tokens") vocab.push_back(str()); else str(); } else { const double x = scalar(et); if (dst) dst->push_back((int64_t)x); }
        }
        std::vector<std::pair<std::string, uint64_t>> off;
        for (uint64_t i = 0; i < nt; i++) { const std::string k = str(); T x; x.dim.resize(rd<uint32_t>()); for (auto &d : x.dim) d = rd<uint64_t>(); x.type = rd<uint32_t>(); off.push_back({ k, rd<uint64_t>() }); t[k] = x; }
        const size_t base = (p + 31) / 32 * 32; for (auto &[k, o] : off) t[k].data = map + base + o;
        return true;
    }
    const T &get(const std::string &k) { auto i = t.find(k); if (i == t.end()) { fprintf(stderr, "missing tensor %s\n", k.c_str()); exit(1); } return i->second; }
    const float *f(const std::string &k) { return (const float *)get(k).data; }
    amd_mat mat(const std::string &k, uint32_t type = 143) { const T &x = get(k); if (x.type != type) { fprintf(stderr, "%s: unexpected type %u\n", k.c_str(), x.type); exit(1); } return { x.data, (int)x.dim[0], (int)x.dim[1] }; }
};
static std::vector<int8_t> g_sign;
static amd_model load(Gguf &g) {
    amd_model m{}; auto n = [&](const char *k) { return g.num[std::string("qwen35.") + k]; };
    m.n_embd = (int)n("embedding_length"); m.n_ff = (int)n("feed_forward_length"); m.n_vocab = (int)g.get("output.weight").dim[1]; m.n_layer = (int)(n("block_count") - n("nextn_predict_layers"));
    m.n_head = (int)n("attention.head_count"); m.n_kv_head = (int)n("attention.head_count_kv"); m.head_dim = (int)n("attention.key_length"); m.rope_dim = (int)n("rope.dimension_count");
    m.k_heads = (int)n("ssm.group_count"); m.v_heads = (int)n("ssm.time_step_rank"); m.d_state = (int)n("ssm.state_size"); m.conv_k = (int)n("ssm.conv_kernel"); m.had_block = (int)g.num["prism.hadamard.block_size"];
    m.rope_base = (float)n("rope.freq_base"); m.eps = (float)n("attention.layer_norm_rms_epsilon");
    m.embd = g.get("token_embd.weight").data; m.head = g.mat("output.weight"); m.out_norm = g.f("output_norm.weight"); m.map = g.map; m.map_len = g.len;
    g_sign.assign(g.signs.begin(), g.signs.end()); size_t o = 0;
    for (int64_t w : g.widths) { if (w == m.n_embd) m.sign_embd = &g_sign[o]; if (w == m.v_heads * m.d_state) m.sign_inner = &g_sign[o]; if (w == m.n_ff) m.sign_ff = &g_sign[o]; o += w; }
    m.mtp = n("nextn_predict_layers") == 1;
    if (m.mtp) { const std::string b = "blk." + std::to_string(m.n_layer) + ".nextn."; m.mtp_proj = g.mat(b + "eh_proj.weight", 2); m.mtp_enorm = g.f(b + "enorm.weight"); m.mtp_hnorm = g.f(b + "hnorm.weight"); m.mtp_norm = g.f(b + "shared_head_norm.weight"); }
    for (int l = 0; l < m.n_layer + m.mtp; l++) {
        const uint32_t ty = l < m.n_layer ? 143 : 2; amd_layer &L = m.layer[l]; const std::string b = "blk." + std::to_string(l) + "."; L.attn = g.t.count(b + "attn_q.weight");
        L.norm = g.f(b + "attn_norm.weight"); L.ffn_norm = g.f(b + "post_attention_norm.weight"); L.gate = g.mat(b + "ffn_gate.weight", ty); L.up = g.mat(b + "ffn_up.weight", ty); L.down = g.mat(b + "ffn_down.weight", ty);
        if (L.attn) { L.q = g.mat(b + "attn_q.weight", ty); L.k = g.mat(b + "attn_k.weight", ty); L.v = g.mat(b + "attn_v.weight", ty); L.o = g.mat(b + "attn_output.weight", ty); L.qnorm = g.f(b + "attn_q_norm.weight"); L.knorm = g.f(b + "attn_k_norm.weight"); continue; }
        L.qkv = g.mat(b + "attn_qkv.weight"); L.z = g.mat(b + "attn_gate.weight"); L.out = g.mat(b + "ssm_out.weight"); L.alpha = g.f(b + "ssm_alpha.weight"); L.beta = g.f(b + "ssm_beta.weight");
        L.dt = g.f(b + "ssm_dt.bias"); L.a = g.f(b + "ssm_a"); L.onorm = g.f(b + "ssm_norm.weight"); L.conv = g.f(b + "ssm_conv1d.weight");
    }
    return m;
}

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
/* greedy generation, with k drafted tokens per pass */
static void generate(const Gguf &g, amd_engine *e, amd_state *s, const std::vector<int32_t> &prompt, int count, int k, int vocab, float p_min, bool show) {
    const int V = e->m.n_vocab; auto top = [&](const float *l) { return (int32_t)argmax(l, V); };
    double a = now(); if (amd_forward(e, s, prompt.data(), (int)prompt.size(), nullptr, 1)) { fprintf(stderr, "forward failed\n"); exit(1); }
    int32_t next = top(amd_logits(e)); double b = now(), td = 0, tv = 0; printf("prompt %zu tokens: %.1f tok/s\n", prompt.size(), prompt.size() / (b - a));
    std::vector<int32_t> out; std::vector<long> tried(k + 1), hit(k + 1); long passes = 0; a = b;
    while ((int)out.size() < count && next != 248046) {
        int32_t t[AMD_MAX_PEND]; t[0] = next; double t0 = now(); const int d = k ? amd_draft(e, s, next, k, vocab, p_min, t + 1, nullptr) : 0, p = s->pos; double t1 = now();
        if (amd_forward(e, s, t, d + 1, nullptr, d + 1)) { fprintf(stderr, "forward failed\n"); exit(1); }
        const float *l = amd_logits(e); int ok = 0; out.push_back(next);
        for (;; ok++) { next = top(l + (size_t)ok * V); if (ok < d) tried[ok]++; if (ok == d || next != t[ok + 1]) break; hit[ok]++; out.push_back(next); }
        if (ok < d && amd_rollback(s, p + 1 + ok)) { fprintf(stderr, "rollback failed\n"); exit(1); }
        td += t1 - t0; tv += now() - t1; passes++;
    }
    b = now(); printf("generated %zu tokens in %.2f s: %.2f tok/s; %ld passes, draft %.1f ms, check %.1f ms, %.2f tokens per pass; accepted", out.size(), b - a, out.size() / (b - a), passes, td / passes * 1e3, tv / passes * 1e3, (double)out.size() / passes);
    for (int i = 0; i < k; i++) printf(" %.0f%%", tried[i] ? 100.0 * hit[i] / tried[i] : 0); printf("\n");
    if (show) { std::string x; for (int32_t i : out) x += text(g, i); printf("----\n%s\n----\n", x.c_str()); }
    out.resize(std::min<size_t>(out.size(), count)); unsigned h = 0; for (int32_t i : out) h = h * 1000003u + (unsigned)i; printf("output hash %08x\n", h);
}

struct Trace { std::string dir; int from = 0; std::map<std::string, int> seen; };
static void compare(const char *name, int layer, const float *a, const float *b, size_t n) {
    double ab = 0, aa = 0, bb = 0, mx = 0; for (size_t i = 0; i < n; i++) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; mx = std::max(mx, fabs((double)a[i] - b[i])); }
    double d = aa + bb - 2 * ab; printf("  %-24s %3d  cos %.7f  rel.err %.2e  max.err %.3g  rms %.3g\n", name, layer, ab / sqrt(aa * bb), sqrt(std::max(0.0, d) / bb), mx, sqrt(bb / n));
}
static void on_trace(void *arg, const char *name, int l, const float *p, int n, int cols, int stride) {
    Trace &t = *(Trace *)arg; if (strcmp(name, "l_out") && strcmp(name, "result_norm") && l > 3) return;
    std::vector<float> a((size_t)n * stride); (void)hipMemcpy(a.data(), p, ((size_t)(n - 1) * stride + cols) * 4, hipMemcpyDeviceToHost);
    auto cmp = [&](const std::string &file, int at, int c, auto f) {
        FILE *fp = fopen((t.dir + "/" + file + ".f32").c_str(), "rb"); if (!fp) return;
        std::vector<float> r((size_t)n * c), g((size_t)n * c); fseek(fp, (long)t.from * c * 4, SEEK_SET); const size_t k = fread(r.data(), 4, r.size(), fp); fclose(fp); if (k != r.size()) return;
        for (int i = 0; i < n; i++) for (int j = 0; j < c; j++) g[(size_t)i * c + j] = f(a[(size_t)i * stride + at + j]);
        compare(file.c_str(), l, g.data(), r.data(), g.size());
    };
    auto id = [](float v) { return v; }; const std::string sfx = l < 0 || !strcmp(name, "result_norm") ? "" : "-" + std::to_string(l);
    if (!strcmp(name, "rows")) { cmp("q_conv_predelta" + sfx, 0, HK * S, [](float v) { return v * 11.313708498984761f; }); cmp("k_conv_predelta" + sfx, HK * S, HK * S, id); return; }
    if (!strcmp(name, "result_norm")) { t.from += l; cmp(name, 0, cols, id); t.from -= l; return; }
    cmp(name + sfx, 0, cols, id);
}
static std::vector<int32_t> read_tokens(const char *f) { std::vector<int32_t> v; FILE *fp = fopen(f, "r"); int x; if (!fp) { perror(f); exit(1); } while (fscanf(fp, "%d", &x) == 1) v.push_back(x); fclose(fp); return v; }
static long meminfo(const char *key) { FILE *f = fopen("/proc/meminfo", "r"); char k[64]; long v, r = 0; while (fscanf(f, "%63s %ld kB", k, &v) >= 2) if (!strncmp(k, key, strlen(key))) { r = v; break; } fclose(f); return r / 1024; }

/* speed of all matrix products of a pass, on the real weights, for different batch sizes */
static void lab(amd_engine *e) {
    const amd_model &m = e->m; const amd_layer *g = nullptr, *a = nullptr; for (int l = 0; l < m.n_layer; l++) (m.layer[l].attn ? a : g) = &m.layer[l];
    struct Set { const char *name; int count; std::vector<const amd_mat *> w; std::vector<float *> y; };
    const int ng = m.n_layer * 3 / 4, na = m.n_layer / 4; std::vector<Set> sets = { { "gate+up", m.n_layer, { &g->gate, &g->up }, { e->g, e->u } }, { "down", m.n_layer, { &g->down }, { e->res } }, { "qkv+z", ng, { &g->qkv, &g->z }, { e->raw, e->z } },
        { "out", ng + na, { &g->out }, { e->res } }, { "head", 1, { &m.head }, { e->logits } } };
    if (a) sets.push_back({ "q+k+v", na, { &a->q, &a->k, &a->v }, { e->raw, e->y, e->z } });
    for (const double t0 = now(); now() - t0 < 0.3; e->wait()) gemm<true>(e, "", 16, e->A, { &g->gate, &g->up }, { e->g, e->u });      /* let the clock rise */
    printf("tokens"); for (auto &s : sets) printf(" %14s", s.name); printf("   all products of a pass\n");
    for (int n : { 1, 2, 3, 4, 5, 6, 8, 16, 128 }) {
        double all = 0; printf("%6d", n);
        for (auto &s : sets) {
            if (n > 16 && !strcmp(s.name, "head")) { printf(" %14s", "-"); continue; }
            double bytes = 0; for (auto w : s.w) bytes += (double)w->out * w->in / 128 * 28;
            std::vector<double> t; const double t0 = now();
            while (t.size() < 5 || now() - t0 < 0.05) { const double b = now(); if (s.w.size() == 1) gemm<true>(e, "", n, e->A, { s.w[0] }, { s.y[0] }); else if (s.w.size() == 2) gemm<true>(e, "", n, e->A, { s.w[0], s.w[1] }, { s.y[0], s.y[1] }); else gemm<true>(e, "", n, e->A, { s.w[0], s.w[1], s.w[2] }, { s.y[0], s.y[1], s.y[2] }); e->wait(); t.push_back(now() - b); }
            std::sort(t.begin(), t.end()); const double md = t[t.size() / 2]; all += md * s.count;
            if (n <= 8) printf(" %9.1f GB/s", bytes / md / 1e9); else printf(" %7.2f TMAC/s", bytes / 28 * 128 * n / md / 1e12);
        }
        printf("   %7.1f ms = %6.1f tok/s\n", all * 1e3, n / all);
    }
}

/* ---- kernels against plain C on random data ---- */
struct Rng { uint64_t r = 88172645463325252ull; uint64_t operator()() { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; } float real() { return (float)((*this)() >> 40) / (1 << 24); } float sym() { return real() * 2 - 1; } };
KERNEL(64) void k_test_put(const float *x, uint32_t *A, int K, int T) {
    const int lane = threadIdx.x, n = blockIdx.y; float v[16]; ld16(x + (size_t)n * K + blockIdx.x * 1024 + lane * 16, v);
    put_ptq(v, lane, A + ((size_t)(n / T) * (K / 128) + blockIdx.x * 8) * block_words(T, K) + n % T, T, block_words(T, K));
}
static float f16(const void *p) { half h; memcpy(&h, p, 2); return (float)h; }
/* y[token][row] = quantized product, one digit and one input at a time */
static void ref_ternary(const uint8_t *w, int K, int rows, const float *x, int n, std::vector<double> &y) {
    std::vector<int8_t> q((size_t)n * K); std::vector<float> sc((size_t)n * K / SB); y.assign((size_t)n * rows, 0);
    for (int t = 0; t < n; t++) for (int g = 0; g < K / SB; g++) {
        const float *p = x + (size_t)t * K + g * SB; float m = 0; for (int i = 0; i < SB; i++) m = std::max(m, fabsf(p[i]));
        const float id = m > 0 ? 127.0f / m : 0.0f; sc[(size_t)t * (K / SB) + g] = m * (1.0f / 127.0f); for (int i = 0; i < SB; i++) q[(size_t)t * K + g * SB + i] = (int8_t)rintf(p[i] * id);
    }
    auto work = [&](int r0, int r1) {
        std::vector<int8_t> d(K);
        for (int r = r0; r < r1; r++) {
            const uint8_t *p = w + (size_t)r * (K / 128 * 28);
            for (int i = 0; i < K; i++) { const uint8_t *b = p + i / 128 * 28; const int j = i % 128; int digit, c; if (j < 80) { digit = j / 16; c = j % 16; } else if (j < 120) { digit = (j - 80) / 8; c = 16 + (j - 80) % 8; } else { digit = (j - 120) / 2; c = 24 + (j - 120) % 2; }
                unsigned v = b[c]; while (digit--) v = v * 3 & 255; d[i] = (int8_t)((v * 3 >> 8) - 1); }
            for (int t = 0; t < n; t++) { double acc = 0; for (int g = 0; g < K / SB; g++) { int s = 0; for (int i = 0; i < SB; i++) s += d[g * SB + i] * q[(size_t)t * K + g * SB + i]; acc += (double)f16(p + g * SB / 128 * 28 + 26) * sc[(size_t)t * (K / SB) + g] * s; } y[(size_t)t * rows + r] = acc; }
        }
    };
    std::vector<std::thread> th; const int nt = 8; for (int i = 0; i < nt; i++) th.emplace_back(work, rows * i / nt, rows * (i + 1) / nt);
    for (auto &t : th) t.join();
}
static bool report(const char *what, double err, double limit) { printf("%-44s largest error %.1e of the RMS value  %s\n", what, err, err <= limit ? "ok" : "FAILED"); return err <= limit; }
static double distance(const float *a, const double *b, size_t n) { double e = 0, s = 0; for (size_t i = 0; i < n; i++) { e = std::max(e, fabs(a[i] - b[i])); s += b[i] * b[i]; if (a[i] != a[i]) return INFINITY; } return e / sqrt(s / n); }
static bool selftest(amd_engine *e) {
    bool ok = true; Rng rnd; const int R[3] = { 1024, 512, 256 }, rows = R[0] + R[1] + R[2]; const size_t wcap = (size_t)rows * 17408 / 128 * 28; uint8_t *w = nullptr; float *x = nullptr, *y = nullptr; const int NM = 32;
    if (hipHostMalloc(&w, wcap, 0) != hipSuccess || hipHostMalloc(&x, (size_t)NM * 17408 * 4, 0) != hipSuccess || hipHostMalloc(&y, (size_t)NM * rows * 4, 0) != hipSuccess) return false;
    for (size_t i = 0; i + 28 <= wcap; i += 28) { for (int k = 0; k < 26; k++) w[i + k] = (uint8_t)(((k < 24 ? rnd() % 243 : rnd() % 81 * 3) * 256 + 242) / 243); const half d = (half)(rnd.sym() * 0.1f); memcpy(w + i + 26, &d, 2); }
    for (int i = 0; i < NM * 17408; i++) x[i] = rnd.sym() * (float)(1 << (i / 640 % 5)) * (i % 97 == 0 ? 4.0f : 1.0f);
    auto host = [&](const void *p) { return (const void *)((const uint8_t *)e->m.map + ((const uint8_t *)p - e->dev)); };     /* so that at() gives p back */
    for (int K : { E, DI, e->m.n_ff }) {
        std::vector<double> ref; ref_ternary(w, K, rows, x, NM, ref); const size_t rb = K / 128 * 28;
        const amd_mat a = { host(w), K, R[0] }, b = { host(w + R[0] * rb), K, R[1] }, c = { host(w + (R[0] + R[1]) * rb), K, R[2] };
        for (int n : { 1, 2, 3, 4, 5, 6, 7, 8, 16, 32 }) {
            const int T = tile_size<true>(n, K), pad = (n + T - 1) / T * T; k_test_put<<<dim3(K / 1024, pad), dim3(64), 0, e->q>>>(x, e->A, K, T);
            memset(y, 0xff, (size_t)NM * rows * 4); float *y1 = y + (size_t)NM * R[0], *y2 = y1 + (size_t)NM * R[1]; gemm<true>(e, "", n, e->A, { &a, &b, &c }, { y, y1, y2 }); e->wait();
            std::vector<float> got((size_t)n * rows); for (int t = 0; t < n; t++) { float *o = &got[(size_t)t * rows]; memcpy(o, y + (size_t)t * R[0], R[0] * 4); memcpy(o + R[0], y1 + (size_t)t * R[1], R[1] * 4); memcpy(o + R[0] + R[1], y2 + (size_t)t * R[2], R[2] * 4); }
            char name[64]; snprintf(name, sizeof name, "ternary product, %d inputs, %d tokens", K, n); ok &= report(name, distance(got.data(), ref.data(), got.size()), 3e-6);
        }
    }
    (void)hipHostFree(w); (void)hipHostFree(x); (void)hipHostFree(y); return ok;
}
int main(int argc, char **argv) {
    const char *model = nullptr, *trace = nullptr, *tokens = nullptr, *out = nullptr; int batch = 256, ctx = 4096, nbench = 0, chunk = 0, layers = 0, gen = 0, vocab = 0; float p_min = 0; bool prof = false, show = false, do_lab = false, test = false; std::vector<int> drafts;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i]; auto next = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
        if (a == "--trace") trace = next(); else if (a == "--tokens") tokens = next(); else if (a == "--logits") out = next(); else if (a == "--batch") batch = atoi(next()); else if (a == "--chunk") chunk = atoi(next());
        else if (a == "--ctx") ctx = atoi(next()); else if (a == "--bench") nbench = atoi(next()); else if (a == "--prof") prof = true; else if (a == "--layers") layers = atoi(next()); else if (a == "--gen") gen = atoi(next()); else if (a == "--draft") drafts.push_back(atoi(next())); else if (a == "--vocab") vocab = atoi(next()); else if (a == "--pmin") p_min = (float)atof(next()); else if (a == "--show") show = true; else if (a == "--lab") do_lab = true; else if (a == "--test") test = true; else model = argv[i];
    }
    if (!model) { printf("usage: %s MODEL.gguf [--batch N] [--ctx N] [--tokens FILE [--trace DIR] [--logits FILE] [--chunk N] | [--gen N [--draft K].. [--vocab N] [--pmin P] [--show]]] [--bench PROMPT_TOKENS] [--prof]\n", argv[0]); return 1; }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    Gguf g; if (!g.open(model)) return 1;
    amd_model m = load(g); if (layers) m.n_layer = layers;
    const long av0 = meminfo("MemAvailable"); double t0 = now(); char err[256] = "";
    amd_engine *e = amd_open(&m, batch, err, sizeof err); if (!e) { fprintf(stderr, "%s\n", err); return 1; }
    const double t1 = now(); amd_state *s = amd_state_new(e, ctx); if (!s) { fprintf(stderr, "out of memory\n"); return 1; }
    printf("opened in %.2f s, %.1f%% of the file in 2 MB pages, state in %.2f s; available memory %ld -> %ld MiB\n", t1 - t0, e->huge * 100, now() - t1, av0, meminfo("MemAvailable"));
    if (test && !selftest(e)) { printf("self-test FAILED\n"); return 1; }
    if (do_lab) lab(e);
    if (tokens && gen) {
        const std::vector<int32_t> t = read_tokens(tokens); if (drafts.empty()) drafts = { 0, 3 };
        for (int k : drafts) { amd_state_reset(s); printf("== draft %d\n", k); generate(g, e, s, t, gen, k, vocab, p_min, show); }
    } else if (tokens) {
        std::vector<int32_t> t = read_tokens(tokens); const int n = (int)t.size(), c = chunk ? chunk : n; std::vector<float> lg((size_t)n * m.n_vocab); Trace tr{ trace ? trace : "", 0, {} };
        if (trace) { e->trace = on_trace; e->trace_arg = &tr; }
        for (int i = 0; i < n; i += c) { tr.from = i; if (amd_forward(e, s, &t[i], std::min(c, n - i), &lg[(size_t)i * m.n_vocab], std::min(c, n - i))) { fprintf(stderr, "forward failed\n"); return 1; } }
        e->trace = nullptr;
        if (out) { FILE *f = fopen(out, "wb"); fwrite(lg.data(), 4, lg.size(), f); fclose(f); printf("logits of %d tokens -> %s\n", n, out); }
    }
    if (nbench) {
        std::vector<int32_t> t(nbench); for (int i = 0; i < nbench; i++) t[i] = 1000 + (i * 7919) % 50000;
        std::vector<float> lg((size_t)AMD_MAX_PEND * m.n_vocab);
        amd_forward(e, s, t.data(), std::min(nbench, 64), lg.data(), 1); amd_state_reset(s);              /* warm up */
        double a = now(); amd_forward(e, s, t.data(), nbench, lg.data(), 1); double b = now(); printf("prompt %d tokens: %.1f tok/s\n", nbench, nbench / (b - a));
        for (int k : { 1, 2, 4, 8 }) { a = now(); int r = 0; for (; r < 24 && (r < 4 || now() - a < 2.5); r++) amd_forward(e, s, t.data(), k, lg.data(), k); b = now(); printf("batches of %d: %.1f ms per pass, %.2f tok/s\n", k, (b - a) / r * 1e3, k * r / (b - a)); }
        if (prof) for (int k : { nbench, 1, 4 }) {
            amd_state_reset(s); e->prof = true; e->ps.clear(); a = now(); amd_forward(e, s, t.data(), k, lg.data(), 1); b = now(); e->prof = false; std::sort(e->ps.begin(), e->ps.end(), [](auto &x, auto &y) { return x.t > y.t; });
            printf("%d tokens, one kernel at a time: %.1f ms\n", k, (b - a) * 1e3); for (auto &p : e->ps) printf("  %-14s %5ld x %8.1f us = %8.2f ms\n", p.k, p.n, p.t / p.n * 1e6, p.t * 1e3);
        }
    }
    amd_state_free(s); amd_close(e); return 0;
}
#endif
