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
#include "amd.h"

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
#include "amd_common.hip.h"
static constexpr int HB = HAD_N / 1024, HWG = 64 * HB;     /* 1024-value blocks per transform (one wave each), and the group that computes one */

/* ------------------------------------------------------------------------------------------------
 * 1. Assembly loops
 * ---------------------------------------------------------------------------------------------- */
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

#define V10(P, d) (LOOP_CLB<P, d##0>), (LOOP_CLB<P, d##1>), (LOOP_CLB<P, d##2>), (LOOP_CLB<P, d##3>), (LOOP_CLB<P, d##4>), (LOOP_CLB<P, d##5>), (LOOP_CLB<P, d##6>), (LOOP_CLB<P, d##7>), (LOOP_CLB<P, d##8>), (LOOP_CLB<P, d##9>)
#define CLOB_VGPRS(P) (LOOP_CLB<P, 1>), (LOOP_CLB<P, 2>), (LOOP_CLB<P, 3>), (LOOP_CLB<P, 4>), (LOOP_CLB<P, 5>), (LOOP_CLB<P, 6>), (LOOP_CLB<P, 7>), (LOOP_CLB<P, 8>), (LOOP_CLB<P, 9>), \
    V10(P, 1), V10(P, 2), V10(P, 3), V10(P, 4), V10(P, 5), V10(P, 6), V10(P, 7), V10(P, 8), V10(P, 9), V10(P, 10), V10(P, 11), V10(P, 12), V10(P, 13), V10(P, 14), V10(P, 15), V10(P, 16)

/* ------------------------------------------------------------------------------------------------
 * 2. Kernels
 * ---------------------------------------------------------------------------------------------- */
/* the same for blocks of HAD_N values: HB waves, wave b holds the 1024 values of block b */
typedef float Mix[HB > 1 ? HB : 1][HB > 1 ? 1024 : 1];
DEV void hadamard(float (&v)[16], int lane, int b, Mix &mix) {
    had<1024>(v, lane);
    if constexpr (HB == 4) {
        b &= 3; for (int i = 0; i < 16; i++) mix[b][lane * 16 + i] = v[i];
        __syncthreads();
        const float s1 = b & 1 ? -0.5f : 0.5f, s2 = b & 2 ? -0.5f : 0.5f, s3 = (b == 1 || b == 2) ? -0.5f : 0.5f;
        for (int i = 0; i < 16; i++) { const int k = lane * 16 + i; v[i] = 0.5f * mix[0][k] + s1 * mix[1][k] + s2 * mix[2][k] + s3 * mix[3][k]; }
    }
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

/* ------------------------------------------------------------------------------------------------
 * 3. Host side
 * ---------------------------------------------------------------------------------------------- */
static constexpr int PEND = AMD_MAX_PEND;
static constexpr int HROWS = 24, HSPARE = 2;     /* rows of small-batch history per layer; the recurrence reads two rows ahead */
static constexpr int MROWS = 24;                 /* hidden states kept for the draft layer */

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

static amd_mat mat(Gguf &g, const std::string &k, uint32_t type = 143) { const Gguf::T &x = g.get(k); if (x.type != type) { fprintf(stderr, "%s: unexpected type %u\n", k.c_str(), x.type); exit(1); } return { x.data, (int)x.dim[0], (int)x.dim[1] }; }
static std::vector<int8_t> g_sign;
static amd_model load(Gguf &g) {
    amd_model m{}; auto n = [&](const char *k) { return g.num[std::string("qwen35.") + k]; };
    m.n_embd = (int)n("embedding_length"); m.n_ff = (int)n("feed_forward_length"); m.n_vocab = (int)g.get("output.weight").dim[1]; m.n_layer = (int)(n("block_count") - n("nextn_predict_layers"));
    m.n_head = (int)n("attention.head_count"); m.n_kv_head = (int)n("attention.head_count_kv"); m.head_dim = (int)n("attention.key_length"); m.rope_dim = (int)n("rope.dimension_count");
    m.k_heads = (int)n("ssm.group_count"); m.v_heads = (int)n("ssm.time_step_rank"); m.d_state = (int)n("ssm.state_size"); m.conv_k = (int)n("ssm.conv_kernel"); m.had_block = (int)g.num["prism.hadamard.block_size"];
    m.rope_base = (float)n("rope.freq_base"); m.eps = (float)n("attention.layer_norm_rms_epsilon");
    m.embd = g.get("token_embd.weight").data; m.head = mat(g, "output.weight"); m.out_norm = g.f("output_norm.weight"); m.map = g.map; m.map_len = g.len;
    g_sign.assign(g.signs.begin(), g.signs.end()); size_t o = 0;
    for (int64_t w : g.widths) { if (w == m.n_embd) m.sign_embd = &g_sign[o]; if (w == m.v_heads * m.d_state) m.sign_inner = &g_sign[o]; if (w == m.n_ff) m.sign_ff = &g_sign[o]; o += w; }
    m.mtp = n("nextn_predict_layers") == 1;
    if (m.mtp) { const std::string b = "blk." + std::to_string(m.n_layer) + ".nextn."; m.mtp_proj = mat(g, b + "eh_proj.weight", 2); m.mtp_enorm = g.f(b + "enorm.weight"); m.mtp_hnorm = g.f(b + "hnorm.weight"); m.mtp_norm = g.f(b + "shared_head_norm.weight"); }
    for (int l = 0; l < m.n_layer + m.mtp; l++) {
        const uint32_t ty = l < m.n_layer ? 143 : 2; amd_layer &L = m.layer[l]; const std::string b = "blk." + std::to_string(l) + "."; L.attn = g.t.count(b + "attn_q.weight");
        L.norm = g.f(b + "attn_norm.weight"); L.ffn_norm = g.f(b + "post_attention_norm.weight"); L.gate = mat(g, b + "ffn_gate.weight", ty); L.up = mat(g, b + "ffn_up.weight", ty); L.down = mat(g, b + "ffn_down.weight", ty);
        if (L.attn) { L.q = mat(g, b + "attn_q.weight", ty); L.k = mat(g, b + "attn_k.weight", ty); L.v = mat(g, b + "attn_v.weight", ty); L.o = mat(g, b + "attn_output.weight", ty); L.qnorm = g.f(b + "attn_q_norm.weight"); L.knorm = g.f(b + "attn_k_norm.weight"); continue; }
        L.qkv = mat(g, b + "attn_qkv.weight"); L.z = mat(g, b + "attn_gate.weight"); L.out = mat(g, b + "ssm_out.weight"); L.alpha = g.f(b + "ssm_alpha.weight"); L.beta = g.f(b + "ssm_beta.weight");
        L.dt = g.f(b + "ssm_dt.bias"); L.a = g.f(b + "ssm_a"); L.onorm = g.f(b + "ssm_norm.weight"); L.conv = g.f(b + "ssm_conv1d.weight");
    }
    return m;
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
KERNEL(64) void k_test_put(const float *x, uint32_t *A, int K, int T) {
    const int lane = threadIdx.x, n = blockIdx.y; float v[16]; ld16(x + (size_t)n * K + blockIdx.x * 1024 + lane * 16, v);
    put_ptq(v, lane, A + ((size_t)(n / T) * (K / 128) + blockIdx.x * 8) * block_words(T, K) + n % T, T, block_words(T, K));
}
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
