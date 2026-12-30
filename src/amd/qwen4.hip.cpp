/* AMD iGPU backend (HIP, RDNA3, wave64) for Qwen4-35B-A3B with T-Qwen4 weights.
 *
 *  1. weight formats and the matrix product
 *  2. kernels
 *  3. host side
 *  4. with -DAMD_MAIN: a program that tests and times the backend by itself
 */
#include "qwen4.h"
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#define AMD_MAX_PEND 8
static constexpr int E = 2048, HC = 4, HD = HC * E, LR = 256, FF = 512, NX = Q4_EXPERTS, NU = 8, NJ = NU + 1;     /* width, residual streams, mixer rank, expert width, experts, used, jobs per token */
static constexpr int HV = 32, H = 16, S = 128, HK = 16, DI = HV * S, CC = (2 * HK + HV) * S, KC = 4;
static constexpr int HKV = 2, D = 256, RD2 = 32, IH = 4, ID = 128, IB = 4, ITOP = 512;                            /* indexer: heads, size, tokens per block, blocks kept */
static constexpr int RS = CC + 128;              /* row of recurrent inputs: q, k, v, {decay, beta} per head */
#include "amd_common.hip.h"

/* ------------------------------------------------------------------------------------------------
 * 1. Weight formats and the matrix product
 *
 * Inputs are Q8 with a scale per 32, as in the CPU reference. Tokens go in tiles of T. Per 32 inputs, T words each:
 * 8 steps of 4 x i8, FP32 scale, i32 sum of the inputs; padded to 64-byte lines.
 *
 * All formats but Q8_0 are unpacked to bytes top - w >= 0 (0..2 ternary, 0..4, 0..26, 0..80), so that
 *   sum w x = top * sum x - sum (top - w) x
 * ---------------------------------------------------------------------------------------------- */
constexpr __host__ __device__ int lines(int T) { return (10 + 16 / T - 1) / (16 / T); }
constexpr __host__ __device__ int chunk_words(int T) { return lines(T) * 16; }
constexpr __host__ __device__ int row_bytes(int type, int K) { return type == Q4_T3_2 ? K / 512 * 108 : type == Q4_P5_1 ? K / 128 * 40 : type == Q4_U27_1 ? K / 128 * 80 : type == Q4_U81_1 ? K / 128 * 108 : K / 32 * 34; }
static int tile_size(int n) { return n <= 4 ? n : 8; }
static float t3_grid(int k) { return k ? (float)exp2((k - 328) / 32.0) : 0.0f; }          /* scales of T3_2 */

DEV uint32_t mul24(uint32_t a, uint32_t b) { return (a & 0xffffffu) * (b & 0xffffffu); }      /* becomes v_mul_u32_u24 */
DEV uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) { return __builtin_amdgcn_perm(hi, lo, sel); }     /* bytes 0..3 of lo, 4..7 of hi */
/* Base-3 bytes: digit j of b is (b * 3^j & 255) * 3 >> 8. Bytes are spread over 16-bit lanes; times 9 moves the next
 * two digits, as a number 0..8, into the high byte, where v_perm looks up 2 - first and 2 - second digit (index 8
 * takes the sign of entry 1, which is the right 0). The rest of the lower lane keeps old digits, subtracted later. */
DEV uint32_t pair_first(uint32_t p) { return perm(0x00000101u, 0x01020202u, p); }
DEV uint32_t pair_second(uint32_t p) { return perm(0x01020001u, 0x02000102u, p); }
struct Spread { uint32_t e, o; DEV void mul(uint32_t m) { e = mul24(e, m); o = mul24(o, m); } DEV uint32_t high() const { return perm(o, e, 0x07030501u); } };     /* high(): byte i holds the high byte of source byte i */
DEV Spread spread(uint32_t w) { return { w & 0x00ff00ffu, perm(0, w, 0x0c030c01u) }; }
DEV uint32_t drop(uint32_t cur, uint32_t old, int by) { return cur - (old & 0xffffu) * by; }
/* 128 ternary weights (24 bytes of 5 digits in q, 2 bytes of 4 digits in the low half of qh) to 2 - digit, 4 per word in input order */
DEV void unpack3(const uint32_t (&q)[6], uint32_t qh, uint32_t (&out)[32]) {
#pragma unroll
    for (int c = 0; c < 4; c++) {                /* weights 0..19 of each 32 */
        Spread s = spread(q[c]); s.mul(9); const uint32_t a = s.high();
        s.mul(9); const uint32_t b1 = s.high(), b = drop(b1, a, 9);
        s.mul(3); const uint32_t d = drop(s.high(), b1, 3);
        out[c * 8] = pair_first(a); out[c * 8 + 1] = pair_second(a); out[c * 8 + 2] = pair_first(b); out[c * 8 + 3] = pair_second(b); out[c * 8 + 4] = 0x02020202u - d;
    }
    Spread h = { perm(0, qh, 0x0c010c00u), 0 }; h.e = mul24(h.e, 9); const uint32_t h1 = h.e, h2 = mul24(h.e, 9);
    const uint32_t ha = perm(h2, h1, 0x07030501u) /* byte 0, 1: pairs of the first byte, 2, 3: of the second */, hb = ha - ((ha & 0xffu) * 9u << 8);
    const uint32_t f = pair_first(hb), g = pair_second(hb), l0 = perm(g, f, 0x05010400u), l1 = perm(g, f, 0x07030602u);
#pragma unroll
    for (int i = 0; i < 2; i++) {                /* 20..27 from two bytes, 28..31 from their fifth digits and qh */
        Spread s = spread(q[4 + i]); s.mul(9); const uint32_t a = s.high();
        s.mul(9); const uint32_t b1 = s.high(), b = drop(b1, a, 9);
        s.mul(3); const uint32_t d = 0x02020202u - drop(s.high(), b1, 3);
        const uint32_t p = perm(b, a, 0x05040100u), q2 = perm(b, a, 0x07060302u), pf = pair_first(p), ps = pair_second(p), qf = pair_first(q2), qs = pair_second(q2), l = i ? l1 : l0;
        uint32_t *o = out + i * 16;
        o[5] = perm(ps, pf, 0x06020400u); o[6] = perm(ps, pf, 0x07030501u); o[13] = perm(qs, qf, 0x06020400u); o[14] = perm(qs, qf, 0x07030501u);
        o[7] = perm(l, d, 0x05040100u); o[15] = perm(l, d, 0x07060302u);
    }
}
/* 128 weights -2..2 to 0..4 = 2 + w, 4 per word (p5: the sign of the sum turns) */
DEV void unpack5(const uint32_t (&q)[10], uint32_t (&out)[32]) {
    const uint64_t field = q[8] | (uint64_t)(q[9] & 0xffffu) << 32;
    auto digit = [](Spread &s) { s.e = mul24(s.e, 5); s.o = mul24(s.o, 5); const uint32_t d = s.high(); s.e &= 0x00ff00ffu; s.o &= 0x00ff00ffu; return d; };
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const uint32_t A = q[2 * c], B = q[2 * c + 1], hb = (uint32_t)(field >> (12 * c)) & 0xfffu; Spread a = spread(A & 0xfefefefeu), b = spread(B & 0xfefefefeu);
        const uint32_t top = (hb & 7u) | (hb & 0x38u) << 5 | (hb & 0x1c0u) << 10 | (hb & 0xe00u) << 15, P = (A & 0x01010101u) << 3 | (B & 0x01010101u) << 4 | top << 5; Spread p = spread(P);
        for (int i = 0; i < 3; i++) out[c * 8 + i] = digit(a);
        for (int i = 0; i < 3; i++) out[c * 8 + 3 + i] = digit(b);
        for (int i = 0; i < 2; i++) out[c * 8 + 6 + i] = digit(p);
    }
}
DEV u4 load4(const uint32_t *p) { return *(const u4u *)p; }
typedef uint32_t u3 __attribute__((ext_vector_type(3)));

/* acc[t] += part of one row that covers inputs [128 * b0, 128 * (b0 + n)); a = activations of input 128 * b0 */
template <int T> struct Sums {
    float acc[T];
    DEV void zero() { for (int t = 0; t < T; t++) acc[t] = 0; }
    /* 32 words of digits of 1 to 4 parts, most significant first; value = top * sum - digits, or digits - top * sum */
    template <int PARTS, bool NEG> DEV void block(const uint32_t (&w)[PARTS][32], int top, float d, const SCALAR_MEM uint32_t *a) {
        float s[T];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const SCALAR_MEM uint32_t *p = a + c * chunk_words(T); int n[T];
            for (int t = 0; t < T; t++) n[t] = 0;
            if constexpr (T <= 2 || PARTS == 1) {
#pragma unroll
                for (int k = 0; k < PARTS; k++) {
                    if (k) for (int t = 0; t < T; t++) n[t] += n[t] << 1;
#pragma unroll
                    for (int i = 0; i < 8; i++)
#pragma unroll
                        for (int t = 0; t < T; t++) n[t] = __builtin_amdgcn_sudot4(false, w[k][c * 8 + i], true, p[i * T + t], n[t], false);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t x = w[0][c * 8 + i];
#pragma unroll
                    for (int k = 1; k < PARTS; k++) x = (x << 1) + x + w[k][c * 8 + i];
#pragma unroll
                    for (int t = 0; t < T; t++) n[t] = __builtin_amdgcn_sudot4(false, x, true, p[i * T + t], n[t], false);
                }
            }
#pragma unroll
            for (int t = 0; t < T; t++) {
                const int bias = top * (int)p[9 * T + t]; const float v = (float)(NEG ? bias - n[t] : n[t] - bias), sc = as<float>((uint32_t)p[8 * T + t]);
                s[t] = c ? __builtin_fmaf(v, sc, s[t]) : v * sc;
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) acc[t] = __builtin_fmaf(d, s[t], acc[t]);
    }
};
DEV float half_of(uint32_t w) { return (float)as<h2>(w).x; }
template <int F, int T> DEV void row_part(Sums<T> &r, const uint8_t *row, int b0, int n, const SCALAR_MEM uint32_t *a, const float *grid) {
    constexpr int CW = 4 * chunk_words(T);
    if constexpr (F == Q4_T3_2) {
        const uint32_t *p = (const uint32_t *)(row + b0 / 4 * 108);
        for (int b = 0; b < n; b += 4, p += 27) {
            const u4 h = load4(p), x0 = load4(p + 4), x1 = load4(p + 8), x2 = load4(p + 12), x3 = load4(p + 16), x4 = load4(p + 20); const u3 x5 = { p[24], p[25], p[26] };
            const uint32_t q[24] = { h.w, x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w, x4.x, x4.y, x4.z, x4.w, x5.x, x5.y, x5.z };
#pragma unroll
            for (int s = 0; s < 4; s++) {
                uint32_t w[1][32]; const uint32_t (&part)[6] = *(const uint32_t (*)[6])(q + 6 * s);
                unpack3(part, (s < 2 ? h.y : h.z) >> (16 * (s & 1)), w[0]); r.template block<1, true>(w, 1, grid[h.x >> (8 * s) & 255u], a + (size_t)(b + s) * CW);
            }
        }
    } else if constexpr (F == Q4_U27_1) {
        const uint32_t *p = (const uint32_t *)(row + b0 * 80);
        for (int b = 0; b < n; b++, p += 20) {
            const u4 x0 = load4(p), x1 = load4(p + 4), x2 = load4(p + 8), x3 = load4(p + 12), x4 = load4(p + 16); uint32_t w[3][32];
            unpack3({ x0.y, x0.z, x0.w, x1.x, x1.y, x1.z }, x0.x >> 16, w[0]); unpack3({ x1.w, x2.x, x2.y, x2.z, x2.w, x3.x }, x3.y, w[1]); unpack3({ x3.z, x3.w, x4.x, x4.y, x4.z, x4.w }, x3.y >> 16, w[2]);
            r.template block<3, true>(w, 13, half_of(x0.x), a + (size_t)b * CW);
        }
    } else if constexpr (F == Q4_U81_1) {
        const uint32_t *p = (const uint32_t *)(row + b0 * 108);
        for (int b = 0; b < n; b++, p += 27) {
            const u4 x0 = load4(p), x1 = load4(p + 4), x2 = load4(p + 8), x3 = load4(p + 12), x4 = load4(p + 16), x5 = load4(p + 20); const uint32_t y0 = p[24], y1 = p[25], y2 = p[26]; uint32_t w[4][32];
            unpack3({ x0.y, x0.z, x0.w, x1.x, x1.y, x1.z }, x0.x >> 16, w[0]); unpack3({ x1.w, x2.x, x2.y, x2.z, x2.w, x3.x }, x3.y, w[1]); unpack3({ x3.z, x3.w, x4.x, x4.y, x4.z, x4.w }, x3.y >> 16, w[2]);
            unpack3({ x5.x, x5.y, x5.z, x5.w, y0, y1 }, y2, w[3]);
            r.template block<4, true>(w, 40, half_of(x0.x), a + (size_t)b * CW);
        }
    } else if constexpr (F == Q4_P5_1) {
        const uint32_t *p = (const uint32_t *)(row + b0 * 40);
        for (int b = 0; b < n; b++, p += 10) {
            const u4 x0 = load4(p), x1 = load4(p + 4); const u2 x2 = *(const u2u *)(p + 8); uint32_t w[1][32];
            unpack5({ x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y }, w[0]); r.template block<1, false>(w, 2, half_of(x2.y >> 16), a + (size_t)b * CW);
        }
    } else {                                     /* Q8_0: 34 bytes per 32 inputs, signed bytes */
        const uint8_t *p = row + b0 * 136;
        for (int b = 0; b < n * 4; b++, p += 34) {
            const SCALAR_MEM uint32_t *q = a + (size_t)b * chunk_words(T); const float d = (float)*(const half *)p; typedef uint32_t w4 __attribute__((ext_vector_type(4), aligned(2))); const w4 lo = *(const w4 *)(p + 2), hi = *(const w4 *)(p + 18); int s[T];
            for (int t = 0; t < T; t++) s[t] = 0;
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int t = 0; t < T; t++) s[t] = __builtin_amdgcn_sudot4(true, i < 4 ? lo[i] : hi[i - 4], true, q[i * T + t], s[t], false);
#pragma unroll
            for (int t = 0; t < T; t++) r.acc[t] = __builtin_fmaf(d * (float)s[t], as<float>((uint32_t)q[8 * T + t]), r.acc[t]);
        }
    }
}

/* Q8 of 16 values per lane; dst = first word of the wave's first input for this token's column, count = values per wave */
DEV void put(const float (&v)[16], int lane, uint32_t *dst, int T) {
    float m = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(v[i]));
    m = fmaxf(m, xl<1>(m));
    const float id = m > 0 ? 127.0f / m : 0.0f; int sum = 0;
    dst += (lane >> 1) * chunk_words(T);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) w |= ((uint32_t)(int)rintf(v[i * 4 + j] * id) & 255u) << (8 * j);
        sum = __builtin_amdgcn_sudot4(true, w, false, 0x01010101u, sum, false);
        dst[((lane & 1) * 4 + i) * T] = w;
    }
    sum += xl<1>(sum);
    if (lane & 1) dst[8 * T] = as<uint32_t>(m * (1.0f / 127.0f)); else dst[9 * T] = (uint32_t)sum;
}
/* column of token n in the activations A of a matrix with K inputs, from input i0 (a multiple of 32) on */
DEV uint32_t *column(uint32_t *A, int K, int T, int n, int i0) { return A + ((size_t)(n / T) * (K / 32) + i0 / 32) * chunk_words(T) + n % T; }

/* ------------------------------------------------------------------------------------------------
 * 2. Kernels
 * ---------------------------------------------------------------------------------------------- */
/* Matrix product: a group of C waves computes 64 rows for one tile of T tokens; every wave takes a slice of the inputs.
 * With parts > 1 the inputs are split over that many groups, whose sums go to y + part * ps and are added by the
 * reader: a group of 16 waves would leave each wave too few registers. */
#define MAXM 5
struct Rows { const uint8_t *w[MAXM]; float *y[MAXM]; int ld[MAXM], end[MAXM], rows[MAXM]; };     /* matrices of one format with the same input; end = running count of row blocks */
template <int F, int T, int C> KERNEL(C * 64) void k_mat(Rows m, int K, const uint32_t *A, int parts, size_t ps) {
    __shared__ float part[C][T][64];
    int i = 0; const int rb = blockIdx.y; while (rb >= m.end[i]) i++;
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), nb = K / 128 / parts / C, tile = blockIdx.x / parts, pt = blockIdx.x % parts, b0 = (pt * C + wv) * nb;
    const int r = (rb - (i ? m.end[i - 1] : 0)) * 64 + lane, rc = min(r, m.rows[i] - 1);
    const SCALAR_MEM uint32_t *a = (const SCALAR_MEM uint32_t *)(uintptr_t)(A + ((size_t)tile * (K / 32) + (size_t)b0 * 4) * chunk_words(T));
    Sums<T> s; s.zero(); row_part<F, T>(s, m.w[i] + (size_t)rc * row_bytes(F, K), b0, nb, a, nullptr);
    float *y = m.y[i] + pt * ps + (size_t)tile * T * m.ld[i] + r;
    if constexpr (C == 1) { if (r < m.rows[i]) for (int t = 0; t < T; t++) y[(size_t)t * m.ld[i]] = s.acc[t]; }
    else {
        for (int t = 0; t < T; t++) part[wv][t][lane] = s.acc[t];
        __syncthreads();
        for (int t = 0; t < T; t++) if (t % C == wv && r < m.rows[i]) { float v = part[0][t][lane]; for (int c = 1; c < C; c++) v += part[c][t][lane]; y[(size_t)t * m.ld[i]] = v; }
    }
}
/* Expert products. Job j of token n uses expert ids[n * NJ + j]; inputs are tiles of one token */
struct Expert { const uint8_t *w[3]; int type[3]; int pad; };       /* gate, up, down */
KERNEL(256) void k_expert_in(const Expert *ex, const int *ids, const uint32_t *A, float *y, const float *grid) {     /* gate and up: 512 rows each, 4 waves of 512 inputs */
    __shared__ float part[4][64];
    const int job = blockIdx.x, n = job / NJ, which = blockIdx.y >> 3, r = (blockIdx.y & 7) * 64 + (threadIdx.x & 63), wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const Expert &e = ex[ids[job]]; const uint8_t *w = e.w[which]; const int ty = __builtin_amdgcn_readfirstlane(e.type[which]);
    const SCALAR_MEM uint32_t *a = (const SCALAR_MEM uint32_t *)(uintptr_t)(A + ((size_t)n * (E / 32) + wv * 16) * chunk_words(1));
    Sums<1> s; s.zero();
    if (ty == Q4_T3_2) row_part<Q4_T3_2, 1>(s, w + r * row_bytes(Q4_T3_2, E), wv * 4, 4, a, grid);
    else if (ty == Q4_P5_1) row_part<Q4_P5_1, 1>(s, w + r * row_bytes(Q4_P5_1, E), wv * 4, 4, a, grid);
    else if (ty == Q4_U27_1) row_part<Q4_U27_1, 1>(s, w + r * row_bytes(Q4_U27_1, E), wv * 4, 4, a, grid);
    else row_part<Q4_Q8_0, 1>(s, w + r * row_bytes(Q4_Q8_0, E), wv * 4, 4, a, grid);
    part[wv][threadIdx.x & 63] = s.acc[0]; __syncthreads();
    if (wv == 0) y[((size_t)job * 2 + which) * FF + r] = part[0][threadIdx.x] + part[1][threadIdx.x] + part[2][threadIdx.x] + part[3][threadIdx.x];
}
KERNEL(64) void k_expert_out(const Expert *ex, const int *ids, const uint32_t *B, float *y, const float *grid) {
    const int job = blockIdx.x, r = blockIdx.y * 64 + threadIdx.x; const Expert &e = ex[ids[job]]; const uint8_t *w = e.w[2]; const int ty = __builtin_amdgcn_readfirstlane(e.type[2]);
    const SCALAR_MEM uint32_t *a = (const SCALAR_MEM uint32_t *)(uintptr_t)(B + (size_t)job * (FF / 32) * chunk_words(1));
    Sums<1> s; s.zero();
    if (ty == Q4_T3_2) row_part<Q4_T3_2, 1>(s, w + r * row_bytes(Q4_T3_2, FF), 0, 4, a, grid);
    else if (ty == Q4_P5_1) row_part<Q4_P5_1, 1>(s, w + r * row_bytes(Q4_P5_1, FF), 0, 4, a, grid);
    else if (ty == Q4_U27_1) row_part<Q4_U27_1, 1>(s, w + r * row_bytes(Q4_U27_1, FF), 0, 4, a, grid);
    else row_part<Q4_Q8_0, 1>(s, w + r * row_bytes(Q4_Q8_0, FF), 0, 4, a, grid);
    y[(size_t)job * E + r] = s.acc[0];
}

/* The same for tiles of T jobs that use one expert, so that its weights are unpacked once for all of them. slots[tile * T + t]
 * = job of column t (a job may fill two columns); inputs are gathered into tiles of T columns first. Same bits as above. */
template <int F, int T, int K> DEV void expert_rows(Sums<T> &s, const uint8_t *w, int r, int b0, const SCALAR_MEM uint32_t *a, const float *grid) { row_part<F, T>(s, w + r * row_bytes(F, K), b0, 4, a, grid); }
#define EXPERT_ROWS(K, b0) do { if (ty == Q4_T3_2) expert_rows<Q4_T3_2, T, K>(s, w, r, b0, a, grid); else if (ty == Q4_P5_1) expert_rows<Q4_P5_1, T, K>(s, w, r, b0, a, grid); \
    else if (ty == Q4_U27_1) expert_rows<Q4_U27_1, T, K>(s, w, r, b0, a, grid); else expert_rows<Q4_Q8_0, T, K>(s, w, r, b0, a, grid); } while (0)
template <int T> KERNEL(64) void k_gather(const uint32_t *from, const int *slots, int per, int chunks, uint32_t *to) {      /* per = jobs per column of from */
    const int i = blockIdx.x * 64 + threadIdx.x, tile = i / chunks, c = i % chunks; const int *sl = slots + (size_t)tile * T;
    uint32_t *o = to + ((size_t)tile * chunks + c) * chunk_words(T);
    for (int t = 0; t < T; t++) { const uint32_t *q = from + ((size_t)(sl[t] / per) * chunks + c) * chunk_words(1); const u4 a = load4(q), b = load4(q + 4); const uint32_t v[10] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, q[8], q[9] }; for (int k = 0; k < 10; k++) o[k * T + t] = v[k]; }
}
template <int T> KERNEL(256) void k_group_in(const Expert *ex, const int *ids, const int *slots, const uint32_t *A, float *y, const float *grid) {
    __shared__ float part[4][T][64];
    const int tile = blockIdx.x, which = blockIdx.y >> 3, lane = threadIdx.x & 63, r = (blockIdx.y & 7) * 64 + lane, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6); const int *sl = slots + (size_t)tile * T;
    const Expert &e = ex[ids[sl[0]]]; const uint8_t *w = e.w[which]; const int ty = __builtin_amdgcn_readfirstlane(e.type[which]);
    const SCALAR_MEM uint32_t *a = (const SCALAR_MEM uint32_t *)(uintptr_t)(A + ((size_t)tile * (E / 32) + wv * 16) * chunk_words(T));
    Sums<T> s; s.zero(); EXPERT_ROWS(E, wv * 4);
    for (int t = 0; t < T; t++) part[wv][t][lane] = s.acc[t];
    __syncthreads();
    for (int t = 0; t < T; t++) if (t % 4 == wv) y[((size_t)sl[t] * 2 + which) * FF + r] = part[0][t][lane] + part[1][t][lane] + part[2][t][lane] + part[3][t][lane];
}
template <int T> KERNEL(64) void k_group_out(const Expert *ex, const int *ids, const int *slots, const uint32_t *B, float *y, const float *grid) {
    const int tile = blockIdx.x, r = blockIdx.y * 64 + threadIdx.x; const int *sl = slots + (size_t)tile * T; const Expert &e = ex[ids[sl[0]]]; const uint8_t *w = e.w[2]; const int ty = __builtin_amdgcn_readfirstlane(e.type[2]);
    const SCALAR_MEM uint32_t *a = (const SCALAR_MEM uint32_t *)(uintptr_t)(B + (size_t)tile * (FF / 32) * chunk_words(T));
    Sums<T> s; s.zero(); EXPERT_ROWS(FF, 0);
    for (int t = 0; t < T; t++) y[(size_t)sl[t] * E + r] = s.acc[t];
}

/* weight j of a 128-weight ternary part, -1..1 (qs = 24 bytes, qh = 2 bytes); one at a time, for lookups and tests */
__host__ __device__ __forceinline__ int trit(const uint8_t *qs, const uint8_t *qh, int j) {
    const int c = j >> 5, i = (j >> 2) & 7, k = j & 3; int b, digit;
    if (i <= 4) { b = qs[4 * c + k]; digit = i; } else if (i <= 6) { b = qs[16 + 2 * c + i - 5]; digit = k; } else if (k < 2) { b = qs[16 + 2 * c + k]; digit = 4; } else { b = qh[c >> 1]; digit = 2 * (c & 1) + k - 2; }
    while (digit--) b = b * 3 & 255;
    return (b * 3 >> 8) - 1;
}
/* embedding row, copied to all residual streams */
KERNEL(128) void k_embed4(const int *tok, const uint8_t *embd, float *x) {
    const int n = blockIdx.x, i0 = threadIdx.x * 16; const uint8_t *q = embd + (size_t)tok[n] * row_bytes(Q4_U27_1, E) + i0 / 128 * 80; const float d = (float)*(const half *)q; float v[16];
    for (int j = 0; j < 16; j++) { const int k = i0 % 128 + j; v[j] = d * (float)(9 * trit(q + 4, q + 2, k) + 3 * trit(q + 28, q + 52, k) + trit(q + 56, q + 54, k)); }
    for (int s = 0; s < HC; s++) st16(x + ((size_t)n * HC + s) * E + i0, v);
}

/* sum of squares over the group of W waves */
template <int W> DEV float group_sum(float s, float (&part)[W]) {
    s = wsum(s); if ((threadIdx.x & 63) == 0) part[threadIdx.x >> 6] = s;
    __syncthreads(); s = part[0]; for (int i = 1; i < W; i++) s += part[i];
    return s;
}
/* xo = x + output of the last block, weighted for each stream (MODE 0: xo is not written); y = rmsnorm(x) * w per stream; A = quantized y.
 * MODE 0: nothing to add, 1: res = one row per token, 2: res = one row per expert job, weights in jw */
template <int MODE> KERNEL(128) void k_mix_in(const float *x, float *xo, const float *res, const float *inject, const float *jw, const float *w, float eps, float *y, uint32_t *A, int T) {
    const int s = blockIdx.x, n = blockIdx.y, id = threadIdx.x, lane = id & 63, i0 = id * 16; __shared__ float part[2]; float v[16], *px = xo + ((size_t)n * HC + s) * E + i0; ld16(x + ((size_t)n * HC + s) * E + i0, v);
    if constexpr (MODE != 0) {
        float r[16]; const float g = inject[n * HC + s];
        if constexpr (MODE == 1) ld16(res + (size_t)n * E + i0, r);
        else for (int j = 0; j < NJ; j++) { float q[16]; const float a = jw[n * NJ + j]; ld16(res + ((size_t)n * NJ + j) * E + i0, q); for (int i = 0; i < 16; i++) r[i] = j ? __builtin_fmaf(a, q[i], r[i]) : a * q[i]; }
        for (int i = 0; i < 16; i++) v[i] = __builtin_fmaf(g, r[i], v[i]);
        st16(px, v);
    }
    float t = 0; for (int i = 0; i < 16; i++) t = __builtin_fmaf(v[i], v[i], t);
    const float k = 1.0f / sqrtf(group_sum(t, part) / E + eps); float g[16]; ld16(w + s * E + i0, g);
    for (int i = 0; i < 16; i++) v[i] = v[i] * k * g[i];
    st16(y + ((size_t)n * HC + s) * E + i0, v); put(v, lane, column(A, HD, T, n, s * E + (id >> 6) * 1024), T);
}
/* Mixer bottleneck (first groups, four tokens each) and the weights of the block's output for each stream (the other
 * groups: one row of the matrix `down`, one block of 128 inputs per lane, for a tile of T tokens) */
static constexpr int MP = 4;                     /* parts of the products with HD inputs */
template <int F, int T> KERNEL(64) void k_mix_mid(const float *lo, size_t ps, int N, const uint16_t *sign, uint32_t *B, const uint8_t *down, const uint32_t *A, float *inject) {
    const int M = (N + 3) / 4;
    if ((int)blockIdx.x >= M) {
        const int u = blockIdx.x - M, tile = u / HC, s = u % HC, lane = threadIdx.x; Sums<T> r; r.zero();
        row_part<F, T>(r, down + (size_t)(LR + s) * row_bytes(F, HD), lane, 1, (const SCALAR_MEM uint32_t *)(uintptr_t)(A + ((size_t)tile * (HD / 32) + lane * 4) * chunk_words(T)), nullptr);
        for (int t = 0; t < T; t++) { const float v = wsum(r.acc[t]); if (lane == 0 && tile * T + t < N) inject[(tile * T + t) * HC + s] = 2.0f * sigmoid(v * (1.0f / HC)); }
        return;
    }
    const int lane = threadIdx.x & 15, n = min((int)(blockIdx.x * 4 + (threadIdx.x >> 4)), N - 1); float v[16];      /* spare lanes repeat the last token */
    for (int p = 0; p < MP; p++) { float q[16]; ld16(lo + p * ps + (size_t)n * LR + lane * 16, q); for (int i = 0; i < 16; i++) v[i] = p ? v[i] + q[i] : q[i]; }
    for (int i = 0; i < 16; i++) v[i] = silu(v[i] * (1.0f / HC));
    if (sign) { flip(v, sign[lane]); had<256>(v, lane); }
    put(v, lane, column(B, LR, T, n, 0), T);
}
/* mean of the gated streams; the result as input of matrices folded with an N-point transform (0 = none) */
template <int N> KERNEL(128) void k_mix_out(const float *y, const float *gate, float *mixed, const uint16_t *sign, uint32_t *A, int T) {
    const int n = blockIdx.x, id = threadIdx.x, lane = id & 63, i0 = id * 16; float v[16];
    for (int s = 0; s < HC; s++) { float a[16], g[16]; ld16(y + ((size_t)n * HC + s) * E + i0, a); ld16(gate + ((size_t)n * HC + s) * E + i0, g); for (int i = 0; i < 16; i++) { const float q = a[i] * sigmoid(g[i]); v[i] = s ? v[i] + q : q; } }
    for (int i = 0; i < 16; i++) v[i] *= 1.0f / HC;
    if (mixed) st16(mixed + (size_t)n * E + i0, v);
    if constexpr (N) { flip(v, sign[id]); had<N>(v, lane); }
    put(v, lane, column(A, E, T, n, id / 64 * 1024), T);
}

/* Expert choice: the NU largest of 256 scores, their softmax weights relative to each other, and the gate of the shared
 * expert. Eight groups per token compute 32 scores each; the one that finishes last sorts them. */
template <class W> KERNEL(256) void k_router(const float *x, const W *w, const float *shared, int *ids, float *jw, float *scores, int *done) {
    const int g = blockIdx.x, n = blockIdx.y, id = threadIdx.x, lane = id & 63, wv = id >> 6; __shared__ float score[NX], top[NU]; __shared__ int before;
    float v[32], s[8]; const float *p = x + (size_t)n * E + lane * 32; for (int i = 0; i < 32; i += 4) { const f4 q = *(const f4u *)(p + i); v[i] = q.x; v[i + 1] = q.y; v[i + 2] = q.z; v[i + 3] = q.w; }
    typedef W w8 __attribute__((ext_vector_type(8), aligned(sizeof(W))));
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const W *q = w + (size_t)(g * 32 + wv * 8 + e) * E + lane * 32; s[e] = 0;
#pragma unroll
        for (int i = 0; i < 32; i += 8) { const w8 r = *(const w8 *)(q + i);
#pragma unroll
            for (int j = 0; j < 8; j++) s[e] = __builtin_fmaf((float)r[j], v[i + j], s[e]); }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) { s[e] = wsum(s[e]); if (lane == 0) scores[n * NX + g * 32 + wv * 8 + e] = s[e]; }
    if (g == 0 && wv == 0) { float r = 0; for (int i = 0; i < 32; i++) r = __builtin_fmaf(shared[lane * 32 + i], v[i], r); r = wsum(r); if (lane == 0) { ids[n * NJ + NU] = NX; jw[n * NJ + NU] = sigmoid(r); } }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE); __syncthreads();
    if (id == 0) before = __scoped_atomic_fetch_add(&done[n], 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    __syncthreads(); if (before != 7) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE); if (id == 0) done[n] = 0;
    const float me = scores[n * NX + id]; score[id] = me; __syncthreads(); int rank = 0;
    for (int i = 0; i < NX; i += 4) { const f4 q = *(const f4 *)(score + i); for (int j = 0; j < 4; j++) rank += q[j] > me || (q[j] == me && i + j < id); }
    if (rank < NU) { top[rank] = me; ids[n * NJ + rank] = id; }
    __syncthreads();
    if (id < NU) { float sum = 0; for (int i = 0; i < NU; i++) sum += expf(top[i] - top[0]); jw[n * NJ + id] = expf(top[id] - top[0]) / sum; }
}
KERNEL(64) void k_expert_act(const float *y, const uint16_t *sign, uint32_t *B, int jobs) {      /* two jobs per wave */
    const int lane = threadIdx.x & 31, job = min((int)(blockIdx.x * 2 + (threadIdx.x >> 5)), jobs - 1); const float *p = y + (size_t)job * 2 * FF + lane * 16; float v[16], u[16]; ld16(p, v); ld16(p + FF, u);
    for (int i = 0; i < 16; i++) v[i] = silu(v[i]) * u[i];
    if (sign) { flip(v, sign[lane]); had<512>(v, lane); }
    put(v, lane, B + (size_t)job * (FF / 32) * chunk_words(1), 1);
}

/* decay and write gates of the delta net; ba = 32 beta rows, 32 alpha rows */
KERNEL(64) void k_gates4(const float *ba, const float *dt, const float *a, float *rows) {
    const int n = blockIdx.x, i = threadIdx.x, h = i & 31; const float s = ba[n * 64 + i];
    if (i < HV) rows[(size_t)n * RS + CC + 2 * h + 1] = sigmoid(s); else { const float z = s + dt[h]; rows[(size_t)n * RS + CC + 2 * h] = expf((z > 20.0f ? z : log1pf(expf(z))) * a[h]); }
}
/* per-head RMS norm and sigmoid gate of the delta net's output */
KERNEL(64) void k_gdn_out4(const float *o, const float *z, const float *w, float eps, const uint16_t *sign, uint32_t *A, int T) {
    const int b = blockIdx.x, n = blockIdx.y, lane = threadIdx.x, i0 = b * 1024 + lane * 16; float v[16], g[16], q[16]; ld16(o + (size_t)n * DI + i0, v); ld16(z + (size_t)n * DI + i0, g); ld16(w + (lane & 7) * 16, q);
    float s = 0; for (int i = 0; i < 16; i++) s = __builtin_fmaf(v[i], v[i], s);
    s += xl<1>(s); s += xl<2>(s); s += xl<4>(s); const float k = 1.0f / sqrtf(s / S + eps);
    for (int i = 0; i < 16; i++) v[i] = v[i] * k * q[i] * sigmoid(g[i]);
    flip(v, sign[b * 64 + lane]); had<1024>(v, lane); put(v, lane, column(A, DI, T, n, b * 1024), T);
}
KERNEL(64) void k_attn_out4(const float *o, const float *qg, const uint16_t *sign, uint32_t *A, int T) {
    const int b = blockIdx.x, n = blockIdx.y, lane = threadIdx.x, i0 = b * 1024 + lane * 16; float v[16], g[16]; ld16(o + (size_t)n * H * D + i0, v); ld16(qg + (size_t)n * 2 * H * D + (i0 / D) * 2 * D + D + i0 % D, g);
    for (int i = 0; i < 16; i++) v[i] *= sigmoid(g[i]);
    if (sign) { flip(v, sign[b * 64 + lane]); had<1024>(v, lane); }
    put(v, lane, column(A, H * D, T, n, b * 1024), T);
}

/* Block selection. Every IB tokens of the cache form a block with one key: the mean of their raw keys, normed and turned
 * to the position of its first token. A token attends to the ITOP blocks that score best, and to the unfinished block. */
KERNEL(64) void k_index(const float *kin, const float *qin, const float *kn, const float *qn, float eps, const float *rot, half *raw, half *pool, float *iq, int pos) {
    const int n = blockIdx.y, u = blockIdx.x, lane = threadIdx.x & 31, d0 = lane * 4, p = pos + n; if (threadIdx.x > 31) return;      /* rot = row of token 0, with IB - 1 rows before it */
    f4 x; int at = n;
    if (u == 0) {
        x = *(const f4u *)(kin + (size_t)n * ID + d0); half *r = raw + (size_t)p * ID + d0; for (int i = 0; i < 4; i++) r[i] = (half)x[i];
        if ((p + 1) % IB) return;
        for (int j = 1; j < IB; j++) { const int o = p - j; if (o >= pos) x += *(const f4u *)(kin + (size_t)(o - pos) * ID + d0); else { const half *h = raw + (size_t)o * ID + d0; x += f4{ (float)h[0], (float)h[1], (float)h[2], (float)h[3] }; } }
        x *= 1.0f / IB; at = n - (IB - 1);
    } else x = *(const f4u *)(qin + ((size_t)n * IH + u - 1) * ID + d0);
    float s = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; s += xl<1>(s); s += xl<2>(s); s += xl<4>(s); s += xl<8>(s); s += xl<16>(s);
    x = x * *(const f4u *)((u ? qn : kn) + d0) * (1.0f / sqrtf(s / ID + eps));
    f4 y; for (int i = 0; i < 4; i++) y[i] = xl<RD2 / 4>(x[i]);
    if (lane < 2 * RD2 / 4) { const float *r = rot + ((ptrdiff_t)at * RD2 + (d0 & (RD2 - 1))) * 2; for (int i = 0; i < 4; i++) x[i] = lane < RD2 / 4 ? x[i] * r[2 * i] - y[i] * r[2 * i + 1] : y[i] * r[2 * i + 1] + x[i] * r[2 * i]; }
    if (u) *(f4u *)(iq + ((size_t)n * IH + u - 1) * ID + d0) = x; else { half *o = pool + (size_t)(p / IB) * ID + d0; for (int i = 0; i < 4; i++) o[i] = (half)x[i]; }
}
KERNEL(64) void k_index_score(const float *iq, const half *pool, float *score, int pos, int stride) {
    const int n = blockIdx.y, b = blockIdx.x * 64 + threadIdx.x, blocks = (pos + n + 1) / IB; if ((int)blockIdx.x * 64 >= blocks) return;
    const SCALAR_MEM u16x *q = (const SCALAR_MEM u16x *)(uintptr_t)(iq + (size_t)n * IH * ID); const u4u *p = (const u4u *)(pool + (size_t)min(b, blocks - 1) * ID); float s[IH] = {};
    for (int i = 0; i < ID / 16; i++) {
        const u4 x = p[2 * i], y = p[2 * i + 1]; float v[16];
#pragma unroll
        for (int j = 0; j < 4; j++) { const h2 a = as<h2>((uint32_t)x[j]), c = as<h2>((uint32_t)y[j]); v[2 * j] = a.x; v[2 * j + 1] = a.y; v[8 + 2 * j] = c.x; v[9 + 2 * j] = c.y; }
#pragma unroll
        for (int h = 0; h < IH; h++) { const u16x l = q[h * (ID / 16) + i];
#pragma unroll
            for (int j = 0; j < 16; j++) s[h] = __builtin_fmaf(as<float>((uint32_t)l[j]), v[j], s[h]); }
    }
    float t = 0; for (int h = 0; h < IH; h++) t += fmaxf(s[h], 0.0f);
    if (b < blocks) score[(size_t)n * stride + b] = t * 0.08838834764831845f;
}
/* the ITOP best blocks of one token in rising order: finds the ITOP-th largest score 8 bits at a time (scores are >= 0,
 * so they sort like integers); among equal ones the earliest are taken */
KERNEL(256) void k_index_pick(const uint32_t *score, int *list, int pos, int stride) {
    const int n = blockIdx.x, id = threadIdx.x, P = (pos + n + 1) / IB; const uint32_t *s = score + (size_t)n * stride; int *out = list + (size_t)n * ITOP;
    if (P <= ITOP) { for (int i = id; i < P; i += 256) out[i] = i; return; }
    __shared__ uint32_t hist[256]; __shared__ int gt[256], eq[256]; __shared__ uint32_t edge; __shared__ int left; uint32_t top = 0; int need = ITOP;
    for (int sh = 24; sh >= 0; sh -= 8) {
        hist[id] = 0; __syncthreads();
        for (int i = id; i < P; i += 256) { const uint32_t v = s[i]; if (sh == 24 || v >> (sh + 8) == top >> (sh + 8)) __hip_atomic_fetch_add(&hist[(v >> sh) & 255u], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
        __syncthreads();
        if (id == 0) { int k = need, b = 255; while (b > 0 && (int)hist[b] < k) k -= hist[b--]; edge = top | (uint32_t)b << sh; left = k; }
        __syncthreads(); top = edge; need = left; __syncthreads();
    }
    const int c = (P + 255) / 256, a = id * c, z = min(a + c, P); int g = 0, q = 0; for (int i = a; i < z; i++) { g += s[i] > top; q += s[i] == top; }
    gt[id] = g; eq[id] = q; __syncthreads(); int go = 0, qo = 0; for (int i = 0; i < id; i++) { go += gt[i]; qo += eq[i]; }
    int at = go + min(qo, need); for (int i = a; i < z; i++) { if (s[i] > top) out[at++] = i; else if (s[i] == top && qo++ < need) out[at++] = i; }
}
/* k_attn for one token over the chosen blocks and the unfinished one */
KERNEL(256) void k_attn_sel(const uint32_t *qs, const half *kc, const half *vc, const int *list, float *o, int pos, int tiles) {
    constexpr int NC = QH; const int kh = blockIdx.x, n = blockIdx.y, id = threadIdx.x, lane = id & 63, wv = id >> 6, P = (pos + n + 1) / IB, B = min(P, ITOP) * IB, M = B + (pos + n + 1) % IB; const int *ls = list + (size_t)n * ITOP;
    auto place = [&](int j) { return j < B ? ls[j / IB] * IB + j % IB : P * IB + j - B; };
    __shared__ float sc[SEG][NC], wm[4][NC]; __shared__ uint32_t wt[SEG / 2][NC];
    const SCALAR_MEM uint32_t *q = (const SCALAR_MEM uint32_t *)(uintptr_t)(qs + (size_t)(kh * tiles + n / 2) * (D / 2) * 16 + (n & 1) * QH); typedef uint32_t u8x __attribute__((ext_vector_type(8), aligned(4)));
    float acc[NC], sum[NC], top[NC]; for (int c = 0; c < NC; c++) acc[c] = 0, sum[c] = 0, top[c] = -1e30f;
    for (int seg = 0; seg < M; seg += SEG) {
        float mx[NC]; for (int c = 0; c < NC; c++) mx[c] = -1e30f;
        for (int part = 0; part < 2; part++) {
            const int j0 = seg + (part * 4 + wv) * 64, j = j0 + lane; float s[NC]; for (int c = 0; c < NC; c++) s[c] = 0;
            if (j0 < M) {
                const uint32_t *kp = (const uint32_t *)(kc + ((size_t)place(min(j, M - 1)) * HKV + kh) * D);
                for (int i = 0; i < D / 2; i += 4) {
                    const u4 k4 = *(const u4u *)(kp + i);
#pragma unroll
                    for (int w = 0; w < 4; w++) { const u8x l = *(const SCALAR_MEM u8x *)(q + (i + w) * 16);
#pragma unroll
                        for (int c = 0; c < NC; c++) s[c] = __builtin_amdgcn_fdot2(as<h2>((uint32_t)k4[w]), as<h2>((uint32_t)l[c]), s[c], false); }
                }
            }
            for (int c = 0; c < NC; c++) { s[c] = j < M ? s[c] * 0.0625f : -1e30f; mx[c] = fmaxf(mx[c], s[c]); sc[(part * 4 + wv) * 64 + lane][c] = s[c]; }
        }
        for (int c = 0; c < NC; c++) { mx[c] = wmax(mx[c]); if (lane == 0) wm[wv][c] = mx[c]; }
        __syncthreads();
        for (int c = 0; c < NC; c++) {
            const float m = fmaxf(top[c], fmaxf(fmaxf(wm[0][c], wm[1][c]), fmaxf(wm[2][c], wm[3][c]))), r = expf(top[c] - m);
            acc[c] *= r; sum[c] *= r; top[c] = m;
            const h2 a = { (half)expf(sc[id * 2][c] - m), (half)expf(sc[id * 2 + 1][c] - m) }; wt[id][c] = as<uint32_t>(a); mx[c] = wsum((float)a.x + (float)a.y);
        }
        __syncthreads();
        for (int c = 0; c < NC; c++) if (lane == 0) wm[wv][c] = mx[c];
        __syncthreads();
        for (int c = 0; c < NC; c++) sum[c] += wm[0][c] + wm[1][c] + wm[2][c] + wm[3][c];
        const int np = min(SEG, M - seg); const half *vp = vc + (size_t)kh * D + id;
        for (int i = 0; i < np; i += 2) {
            const h2 v = { vp[(size_t)place(seg + i) * HKV * D], i + 1 < np ? vp[(size_t)place(seg + i + 1) * HKV * D] : (half)0 };
#pragma unroll
            for (int c = 0; c < NC; c++) acc[c] = __builtin_amdgcn_fdot2(v, as<h2>(wt[i / 2][c]), acc[c], false);
        }
        __syncthreads();
    }
    for (int c = 0; c < NC; c++) o[((size_t)n * H + kh * QH + c) * D + id] = acc[c] / sum[c];
}

/* input of the draft layer: for each stream one column [normed embedding | normed hidden state], HC columns per token */
KERNEL(128) void k_draft_in(const float *emb, const float *hid, const float *we, const float *wh, float eps, uint32_t *A, int T) {
    const int u = blockIdx.x, n = blockIdx.y, id = threadIdx.x, i0 = id * 16; __shared__ float part[2]; float v[16], g[16];
    ld16(u == HC ? emb + (size_t)n * HD + i0 : hid + ((size_t)n * HC + u) * E + i0, v); ld16(u == HC ? we + i0 : wh + u * E + i0, g);
    float t = 0; for (int i = 0; i < 16; i++) t = __builtin_fmaf(v[i], v[i], t);
    const float k = 1.0f / sqrtf(group_sum(t, part) / E + eps); for (int i = 0; i < 16; i++) v[i] = v[i] * k * g[i];
    if (u == HC) for (int s = 0; s < HC; s++) put(v, id & 63, column(A, 2 * E, T, n * HC + s, id / 64 * 1024), T); else put(v, id & 63, column(A, 2 * E, T, n * HC + u, E + id / 64 * 1024), T);
}
/* scores in vocabulary order */
KERNEL(256) void k_scores(const float *hi, const float *lo, const int *row, float *out, int nh, int nl) {
    const int v = blockIdx.x * 256 + threadIdx.x, n = blockIdx.y; if (v >= nh + nl) return;
    const int r = row[v]; out[(size_t)n * (nh + nl) + v] = r < nh ? hi[(size_t)n * nh + r] : lo[(size_t)n * nl + r - nh];
}

/* n-gram memory: input rows from the table; then key and value of each stream, gate, and the normed value for the convolution */
KERNEL(128) void k_ple_in(const float *emb, uint32_t *A, int T) { float v[16]; const int n = blockIdx.x, id = threadIdx.x; ld16(emb + (size_t)n * E + id * 16, v); put(v, id & 63, column(A, E, T, n, id / 64 * 1024), T); }
KERNEL(128) void k_ple_gate(float *x, const float *key, const float *value, const float *wk, const float *wq, const float *wc, float eps, float *hist) {
    const int s = blockIdx.x, n = blockIdx.y, id = threadIdx.x, i0 = id * 16; const size_t at = ((size_t)n * HC + s) * E + i0; __shared__ float part[2]; float a[16], q[16], g[16], b[16];
    ld16(x + at, q); ld16(key + at, a); float t = 0, u = 0; for (int i = 0; i < 16; i++) { t = __builtin_fmaf(q[i], q[i], t); u = __builtin_fmaf(a[i], a[i], u); }
    t = group_sum(t, part); __syncthreads(); u = group_sum(u, part); __syncthreads();
    ld16(wq + s * E + i0, g); ld16(wk + s * E + i0, b); float dot = 0; for (int i = 0; i < 16; i++) dot = __builtin_fmaf(q[i] * g[i], a[i] * b[i], dot);
    dot = group_sum(dot, part) / sqrtf(t / E + eps) / sqrtf(u / E + eps) / sqrtf((float)E); __syncthreads();
    const float m = sqrtf(fmaxf(fabsf(dot), 1e-6f)), gate = sigmoid(dot > 0 ? m : dot < 0 ? -m : 0.0f);
    ld16(value + (size_t)n * E + i0, a); t = 0; for (int i = 0; i < 16; i++) { a[i] *= gate; t = __builtin_fmaf(a[i], a[i], t); q[i] += a[i]; }
    st16(x + at, q); const float k = 1.0f / sqrtf(group_sum(t, part) / E + eps); ld16(wc + s * E + i0, g); for (int i = 0; i < 16; i++) a[i] = a[i] * k * g[i];
    st16(hist + at, a);
}
KERNEL(64) void k_ple_conv(float *x, const float *hist, const uint16_t *w) {     /* hist = row of token 0, with 9 rows before it */
    const int n = blockIdx.y, c = blockIdx.x * 64 + threadIdx.x; float s = 0;
    for (int k = 0; k < 4; k++) s += as<float>((uint32_t)w[c * 4 + k] << 16) * hist[((ptrdiff_t)n - (3 - k) * 3) * HD + c];
    x[(size_t)n * HD + c] += silu(s);
}

/* ------------------------------------------------------------------------------------------------
 * 3. Host side
 * ---------------------------------------------------------------------------------------------- */
#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>
static constexpr int PEND = AMD_MAX_PEND, HROWS = 24, HSPARE = 2;      /* as in amd.hip.cpp: history rows of small batches */
static constexpr int PH = 9;                     /* rows before the current one that the n-gram convolution reads */
/* Copies weights from the file with a few threads, past the page cache (O_DIRECT): with it, a second copy of everything
 * passes through memory, which makes the kernel swap out the first. Falls back to the mapping if the file system refuses. */
struct Reader {
    struct Job { uint8_t *to; const uint8_t *from; size_t n; };
    const uint8_t *map = nullptr; int fd = -1; std::vector<std::thread> th; std::mutex mu; std::condition_variable work, idle; const Job *jobs = nullptr; size_t count = 0, busy = 0; bool stop = false; std::atomic<size_t> next{ 0 }, ready{ 0 };
    static constexpr size_t PART = 1 << 20, AL = 4096;
    void open(const q4_model &m, int threads) {
        char path[64]; snprintf(path, sizeof path, "/proc/self/fd/%d", m.map_fd); map = (const uint8_t *)m.map; if (m.map_fd >= 0) fd = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        for (int i = 0; i < threads; i++) th.emplace_back([this] { size_t seen = 0; std::unique_lock<std::mutex> l(mu); for (;;) { work.wait(l, [&] { return stop || (jobs && turn != seen); }); if (stop) return; seen = turn; busy++; l.unlock(); run(); l.lock(); if (!--busy) idle.notify_all(); } });
    }
    size_t turn = 0;
    void copy(const Job &j) {
        thread_local struct Buf { void *p = nullptr; ~Buf() { free(p); } } b; if (!b.p && posix_memalign(&b.p, AL, PART + 2 * AL)) b.p = nullptr;
        for (size_t at = 0; at < j.n; at += PART) {
            const size_t n = std::min(PART, j.n - at), off = (size_t)(j.from + at - map), skip = off % AL, want = (skip + n + AL - 1) / AL * AL; ssize_t got = -1;
            if (fd >= 0 && b.p) do got = pread(fd, b.p, want, (off_t)(off - skip)); while (got < 0 && errno == EINTR);
            memcpy(j.to + at, got >= (ssize_t)(skip + n) ? (const uint8_t *)b.p + skip : j.from + at, n);
        }
    }
    void run() { for (size_t i; (i = next++) < count; ready++) copy(jobs[i]); }
    /* starts copying; the jobs must stay until finish(), which helps and then waits */
    void start(const std::vector<Job> &v) { std::lock_guard<std::mutex> l(mu); jobs = v.data(); count = v.size(); next = 0; ready = 0; turn++; work.notify_all(); }
    void finish() { run(); std::unique_lock<std::mutex> l(mu); idle.wait(l, [&] { return !busy; }); jobs = nullptr; }
    void read(const std::vector<Job> &v) { if (v.size() == 1) copy(v[0]); else if (!v.empty()) { start(v); finish(); } }
    ~Reader() { { std::lock_guard<std::mutex> l(mu); stop = true; } work.notify_all(); for (auto &t : th) t.join(); if (fd >= 0) close(fd); }
};

struct q4_engine {
    Reader reader;
    q4_model m; int nmax = 0; bool pin = false, registered = false; const uint8_t *dev = nullptr; double huge = 0; hipStream_t q = nullptr;
    uint8_t *stage = nullptr; size_t stage_cap = 0, stage_at = 0;                    /* pin = 0: copies of the weights in use */
    bool keep = false, frozen = false; std::map<const void *, const void *> kept;                               /* benchmarks: copies stay; frozen = every expert in use is there already */
    uint16_t *sg256 = nullptr, *sg512 = nullptr, *sg2048 = nullptr, *sg4096 = nullptr; float *grid = nullptr; Expert *ex = nullptr;
    int *tok = nullptr; float *rot = nullptr, *emb = nullptr, *logits = nullptr;     /* host visible */
    float *scores = nullptr, *yh = nullptr, *yl = nullptr, *iq = nullptr, *kin = nullptr, *qin = nullptr, *hid = nullptr, *dlog = nullptr, *mrot = nullptr; int *done = nullptr, *list = nullptr, *mtok = nullptr; std::vector<int32_t> token_at;      /* token_at = token of each output row */
    float *x = nullptr, *y = nullptr, *lo = nullptr, *gate = nullptr, *mixed = nullptr, *inject = nullptr, *res = nullptr, *jres = nullptr, *jin = nullptr, *jw = nullptr, *raw = nullptr, *rows = nullptr, *z = nullptr, *o = nullptr, *ba = nullptr, *kq = nullptr;
    int group = 8;                 /* passes of this many tokens or more compute the jobs of an expert together */
    int *ids = nullptr, *slots = nullptr; uint32_t *G = nullptr, *A = nullptr, *B = nullptr, *qs = nullptr; std::vector<void *> dmem, hmem;
    int pick = 0;                  /* tests: 1 = block selection for short texts too, -1 = never */
    bool prof = false; double t_last = 0, t_fwd = 0, t_read = 0; struct P { const char *k; double t; long n; }; std::vector<P> ps;
    void (*trace)(void *, const char *, int, const float *, int, int, int) = nullptr; void *trace_arg = nullptr;
    void (*force)(void *, int, float *, int) = nullptr;      /* tests: replaces the streams before layer l */

    /* keep: weights are copied when first used, into areas of 2 MB pages that grow while at least 2 GB of memory stay free.
     * Experts have their own areas. */
    struct Area { uint8_t *p; size_t cap, at; }; std::vector<Area> fixed, moving; std::vector<uint8_t> have; long dropped = 0, loaded = 0;
    static inline size_t pretend = 0;      /* tests: available memory */
    static size_t available() { if (pretend) return pretend; FILE *f = fopen("/proc/meminfo", "r"); char k[64]; long v = 0; while (f && fscanf(f, "%63s %ld kB", k, &v) >= 1) if (!strcmp(k, "MemAvailable:")) break; if (f) fclose(f); return (size_t)v << 10; }
    bool grow(std::vector<Area> &to, size_t bytes, size_t margin = (size_t)2450 << 20) {
        constexpr size_t P = 2 << 20; const size_t cap = (std::max<size_t>(bytes, 128 << 20) + P - 1) / P * P; if (available() < cap + margin) return false;
        void *v = nullptr; if (posix_memalign(&v, P, cap)) return false;
        (void)madvise(v, cap, MADV_HUGEPAGE); for (size_t i = 0; i < cap; i += 4096) ((volatile uint8_t *)v)[i] = 0;
        if (hipHostRegister(v, cap, hipExtHostRegisterCoarseGrained) != hipSuccess) { free(v); return false; }
        to.push_back({ (uint8_t *)v, cap, 0 }); return true;
    }
    const uint8_t *place(Area &a, const void *p, size_t bytes) {
        uint8_t *d = a.p + a.at; void *g = nullptr; std::vector<Reader::Job> v;
        if (bytes < 1 << 16) memcpy(d, p, bytes); else for (size_t i = 0; i < bytes; i += 4 << 20) v.push_back({ d + i, (const uint8_t *)p + i, std::min<size_t>(4 << 20, bytes - i) });
        reader.read(v); a.at += (bytes + 255) & ~(size_t)255; return hipHostGetDevicePointer(&g, d, 0) == hipSuccess ? (const uint8_t *)g : nullptr;
    }
    const uint8_t *keep_fixed(const void *p, size_t bytes) {
        for (Area &a : fixed) if (a.cap - a.at >= bytes + 256) return place(a, p, bytes);
        bool ok = grow(fixed, bytes + 256); while (!ok && shed()) { full = true; ok = grow(fixed, bytes + 256); }      /* idle experts make room */
        if (!ok) { fprintf(stderr, "AMD backend: not enough free memory for the weights\n"); exit(1); }
        return place(fixed.back(), p, bytes);
    }
    /* An expert's three matrices lie together. An expert that finds no room takes the place of the one of the same size
     * that was not used for the longest time; this happens after wait(), so only the experts of this call are in use. */
    std::vector<uint32_t> used; uint32_t clock = 0; int here = 0;      /* here = experts in memory */
    int layers() const { return m.n_layer + (m.mtp ? 1 : 0); }
    size_t expert_bytes(int l, int x, int k) const { const q4_layer &L = m.layer[l]; const q4_mat &w = k == 0 ? L.gate[x] : k == 1 ? L.up[x] : L.down[x]; return ((size_t)w.out * row_bytes(w.type, w.in) + 255) & ~(size_t)255; }
    size_t expert_bytes(int l, int x) const { return expert_bytes(l, x, 0) + expert_bytes(l, x, 1) + expert_bytes(l, x, 2); }
    const uint8_t *room(size_t bytes) {
        for (size_t i = moving.size() > 2 ? moving.size() - 2 : 0; i < moving.size(); i++) if (moving[i].cap - moving[i].at >= bytes) { const uint8_t *p = moving[i].p + moving[i].at; moving[i].at += bytes; return p; }
        if (full || !grow(moving, bytes)) { full = true; return nullptr; }
        moving.back().at = bytes; return moving.back().p;
    }
    bool full = false; std::vector<const uint8_t *> host;        /* where each expert was copied to */
    /* gives an expert its place; its three copies are added to jobs */
    void fill(int l, int x, const uint8_t *to, std::vector<Reader::Job> &jobs) {
        const q4_layer &L = m.layer[l]; const q4_mat *w[3] = { &L.gate[x], &L.up[x], &L.down[x] }; const int i = l * (NX + 1) + x; void *g = nullptr; host[i] = to;
        if (hipHostGetDevicePointer(&g, (void *)to, 0) != hipSuccess) { fprintf(stderr, "AMD backend: no device address\n"); exit(1); }
        for (int k = 0; k < 3; k++) { jobs.push_back({ (uint8_t *)to, (const uint8_t *)w[k]->w, (size_t)w[k]->out * row_bytes(w[k]->type, w[k]->in) }); ex[i].w[k] = (const uint8_t *)g; ex[i].type[k] = w[k]->type; const size_t n = expert_bytes(l, x, k); to += n; g = (uint8_t *)g + n; }
        have[i] = 1;
    }
    /* empties the area of experts that has been idle for the longest time and holds at least bytes; its number, or -1. The
     * experts of the current call are never touched. */
    int empty_area(size_t bytes) {
        int best = -1; uint32_t when = clock;
        for (int a = 0; a < (int)moving.size(); a++) { if (moving[a].cap < bytes) continue; uint32_t last = 0; for (size_t i = 0; i < have.size(); i++) if (have[i] && host[i] >= moving[a].p && host[i] < moving[a].p + moving[a].cap) last = std::max(last, used[i]); if (last < when) { when = last; best = a; } }
        if (best < 0) return -1;
        wait(); const Area &a = moving[best]; for (size_t i = 0; i < have.size(); i++) if (have[i] && host[i] >= a.p && host[i] < a.p + a.cap) { have[i] = 0; here--; dropped++; }
        return best;
    }
    /* gives the memory of such an area back */
    bool shed() { const int a = empty_area(0); if (a < 0) return false; (void)hipHostUnregister(moving[a].p); free(moving[a].p); moving.erase(moving.begin() + a); return true; }
    /* room for an expert whose size has none to replace: an idle area starts anew, which needs no new memory. When every
     * area is in use by this layer, the layer comes before the margin for other programs. */
    const uint8_t *make_room(size_t bytes) {
        if (const int a = empty_area(bytes); a >= 0) { Area r = moving[a]; r.at = bytes; moving.erase(moving.begin() + a); moving.push_back(r); return r.p; }
        if (!grow(moving, bytes, (size_t)600 << 20)) return nullptr;
        moving.back().at = bytes; return moving.back().p;
    }
    /* makes room for bytes of other data; three areas stay, enough for all experts of any layer */
    void reserve(size_t bytes) { while (keep && moving.size() > 3 && available() < bytes + ((size_t)2100 << 20) && shed()) full = true; }
    void experts(int l, const int *ids, int count) {     /* makes the experts of layer l named in ids available */
        clock++; for (int j = 0; j < count; j++) { used[l * (NX + 1) + ids[j]] = clock; hits[l * (NX + 1) + ids[j]]++; }
        if (here == (int)have.size()) return;
        std::vector<Reader::Job> jobs;
        for (int j = 0; j < count; j++) {
            const int i = l * (NX + 1) + ids[j]; if (have[i]) continue;
            const size_t n = expert_bytes(l, ids[j]); const uint8_t *p = room(n);
            if (!p) {
                int old = -1; for (int v = 0; v < (int)have.size(); v++) if (have[v] && used[v] != clock && (old < 0 || used[v] < used[old]) && expert_bytes(v / (NX + 1), v % (NX + 1)) == n) old = v;
                if (old >= 0) { have[old] = 0; here--; p = host[old]; dropped++; }
                else p = make_room(n);
                if (!p) { fprintf(stderr, "AMD backend: not enough free memory for the experts of one layer\n"); exit(1); }
            }
            fill(l, ids[j], p, jobs); here++; loaded++;
        }
        reader.read(jobs);
    }
    /* loads all experts, or as many as fit, and the other weights; returns the share of the experts */
    std::vector<uint32_t> hits;      /* how often each expert was chosen, as far as the CPU saw; decides which are loaded first */
    double preload(void (*progress)(void *, size_t, size_t), void *arg) {
        for (int l = 0; l < layers(); l++) { const q4_layer &L = m.layer[l]; for (const q4_mat *w : { &L.idx_q, &L.idx_k, &L.mix[0].down_inject, &L.mix[0].up, &L.mix[1].down_inject, &L.mix[1].up, &L.qkvz, &L.beta_alpha, &L.out, &L.q, &L.k, &L.v, &L.o }) if (w->w) (void)at(*w); }
        (void)at(m.embd); (void)at(m.head_hi); (void)at(m.head_lo);
        if (fixed.empty() || fixed.back().cap - fixed.back().at < (size_t)110 << 20) (void)grow(fixed, (size_t)110 << 20);      /* for the norms and routers, copied when first used */
        reserve((size_t)300 << 20);
        std::vector<Reader::Job> jobs; const int all = (int)have.size();
        std::vector<int> order; for (int x = NX; x >= 0; x--) for (int l = 0; l < layers(); l++) order.push_back(l * (NX + 1) + x);
        std::stable_sort(order.begin() + layers(), order.end(), [&](int a, int b) { return hits[a] > hits[b]; });      /* the shared experts come first */
        for (int i : order) if (const int l = i / (NX + 1), x = i % (NX + 1); !have[i]) if (const uint8_t *p = room(expert_bytes(l, x))) fill(l, x, p, jobs);
        std::sort(jobs.begin(), jobs.end(), [](const Reader::Job &a, const Reader::Job &b) { return a.from < b.from; });      /* in file order */
        reader.start(jobs); while (progress && reader.ready < jobs.size()) { progress(arg, reader.ready, jobs.size()); std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
        reader.finish();
        here = 0; for (uint8_t h : have) here += h; return (double)here / all;
    }

    /* device address of a weight; without pin or keep the copy is good until the next release() */
    template <class V> const V *at(const V *p, size_t bytes) {
        if (!p) return nullptr;
        if (pin) return (const V *)(dev + ((const uint8_t *)p - (const uint8_t *)m.map));
        if (keep) { auto i = kept.find(p); if (i != kept.end()) return (const V *)i->second; }
        if (keep) return (const V *)(kept[p] = keep_fixed(p, bytes));
        if (stage_at + bytes > stage_cap) { fprintf(stderr, "AMD backend: copy area too small\n"); exit(1); }
        uint8_t *d = stage + stage_at; memcpy(d, p, bytes); stage_at += (bytes + 255) & ~(size_t)255; return (const V *)d;
    }
    const uint8_t *at(const q4_mat &w) { return at((const uint8_t *)w.w, (size_t)w.out * row_bytes(w.type, w.in)); }
    void release() { if (!pin && !keep) { wait(); stage_at = 0; } }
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
static constexpr int MROWS = 32;
struct q4_state {
    q4_engine *e; int ctx = 0, cap = 0, pos = 0, h = KC - 1, pend = 0, ph = PH;      /* h, pend: see amd_state; ph = next row of the n-gram history */
    float *M[Q4_MAX_LAYERS]{}, *raw[Q4_MAX_LAYERS]{}, *rows[Q4_MAX_LAYERS]{}, *ple = nullptr; half *k[Q4_MAX_LAYERS]{}, *v[Q4_MAX_LAYERS]{}; std::vector<int32_t> toks;
    half *ik[Q4_MAX_LAYERS]{}, *ip[Q4_MAX_LAYERS]{}; float *score = nullptr;         /* block selection: raw key of each token, key of each block */
    /* draft layer: row i of its cache holds token i+1 with the streams of token i. mpos rows are valid; mh = streams
     * from position mbase on */
    float *mh = nullptr; int mbase = 0, mpos = 0, mnext = -1; bool draft = false;
};
#define RUN(e, name, gx, gy, wg, ...) do { name<<<dim3(gx, gy), dim3(wg), 0, (e)->q>>>(__VA_ARGS__); (e)->tick(#name); } while (0)

/* product of up to MAXM matrices of one format with the quantized input A; the wave count per group follows the row
 * length. Rows of HD inputs are split into MP parts: the result is the sum of the MP arrays y, y + ps, ... */
template <int F, int C> static void product_t(q4_engine *e, int n, const Rows &m, int K, const uint32_t *A, size_t ps) {
    const int T = tile_size(n), parts = K == HD ? MP : 1; const dim3 g((n + T - 1) / T * parts, m.end[MAXM - 1]), wg(C * 64);
    switch (T) { case 1: k_mat<F, 1, C><<<g, wg, 0, e->q>>>(m, K, A, parts, ps); break; case 2: k_mat<F, 2, C><<<g, wg, 0, e->q>>>(m, K, A, parts, ps); break; case 3: k_mat<F, 3, C><<<g, wg, 0, e->q>>>(m, K, A, parts, ps); break;
    case 4: k_mat<F, 4, C><<<g, wg, 0, e->q>>>(m, K, A, parts, ps); break; default: k_mat<F, 8, C><<<g, wg, 0, e->q>>>(m, K, A, parts, ps); }
}
struct Part { const uint8_t *w; int rows; float *y; int ld; };
static void product(q4_engine *e, const char *what, int type, int K, int n, const uint32_t *A, std::initializer_list<Part> ps, size_t part = 0) {
    Rows m{}; int end = 0, i = 0; for (const Part &p : ps) if (p.w) { m.w[i] = p.w; m.y[i] = p.y; m.ld[i] = p.ld; m.rows[i] = p.rows; m.end[i++] = end += (p.rows + 63) / 64; }
    for (; i < MAXM; i++) m.end[i] = end;
    auto run = [&]<int F> { if (K == LR) product_t<F, 1>(e, n, m, K, A, 0); else if (K == DI) product_t<F, 8>(e, n, m, K, A, 0); else product_t<F, 4>(e, n, m, K, A, part); };
    if (type == Q4_U81_1) product_t<Q4_U81_1, 4>(e, n, m, K, A, 0); else if (type == Q4_Q8_0) run.operator()<Q4_Q8_0>(); else run.operator()<Q4_U27_1>();
    e->tick(what);
}

q4_engine *q4_open(const q4_model *m, int max_batch, int pin, char *err, size_t cap) {
    auto fail = [&](q4_engine *e, const char *msg) -> q4_engine * { snprintf(err, cap, "AMD backend: %s", msg); q4_close(e); return nullptr; };
    int nd = 0; if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) return fail(nullptr, "no HIP device");
    q4_engine *e = new q4_engine; e->m = *m; e->pin = pin > 0; e->nmax = std::max(8, (max_batch + 7) / 8 * 8);
    if (hipStreamCreate(&e->q) != hipSuccess) return fail(e, "cannot create a stream");
    if (pin < 0) e->reader.open(*m, 6);
    if (pin > 0) {
        void *d = nullptr; e->huge = huge_pages(m->map, m->map_len);
        if (hipHostRegister((void *)m->map, m->map_len, hipExtHostRegisterCoarseGrained) != hipSuccess) return fail(e, "cannot map the model file for the GPU");
        e->registered = true; if (hipHostGetDevicePointer(&d, (void *)m->map, 0) != hipSuccess) return fail(e, "no device address for the model file");
        e->dev = (const uint8_t *)d;
    } else { e->keep = pin < 0; for (size_t c = (size_t)e->layers() * (NX + 1); e->have.empty();) { e->have.assign(c, 0); e->used.assign(c, 0); e->hits.assign(c, 0); e->host.assign(c, nullptr); } e->stage_cap = (size_t)512 << 20; if (!e->keep && !e->halloc(e->stage, e->stage_cap)) return fail(e, "out of memory"); }
    const size_t N = e->nmax, W = chunk_words(1), V = m->n_vocab;
    bool ok = e->halloc(e->sg256, 16) && e->halloc(e->sg512, 32) && e->halloc(e->sg2048, 128) && e->halloc(e->sg4096, 256) && e->halloc(e->grid, 256) && e->halloc(e->ex, (size_t)e->layers() * (NX + 1)) && e->halloc(e->tok, N) && e->halloc(e->rot, (N + IB) * RD2 * 2) && e->halloc(e->mrot, (N + IB) * RD2 * 2) && e->halloc(e->mtok, N) && e->dalloc(e->hid, (N + 1) * HD) && e->halloc(e->dlog, V + 256) && e->dalloc(e->yh, PEND * (size_t)(m->head_hi.out + 64)) && e->dalloc(e->yl, PEND * (size_t)(m->head_lo.out + 64)) && e->dalloc(e->scores, N * NX) && e->dalloc(e->done, N) && e->dalloc(e->list, N * ITOP) && e->dalloc(e->iq, N * IH * ID) && e->dalloc(e->kin, N * ID) && e->dalloc(e->qin, N * IH * ID) && e->halloc(e->emb, N * E)
        && e->halloc(e->logits, PEND * (V + 128)) && e->dalloc(e->x, N * HD) && e->dalloc(e->y, N * HD) && e->dalloc(e->lo, N * LR * MP) && e->dalloc(e->gate, N * HD) && e->dalloc(e->mixed, N * E) && e->dalloc(e->inject, N * HC) && e->dalloc(e->res, N * E)
        && e->dalloc(e->jres, N * NJ * E) && e->dalloc(e->jin, N * NJ * 2 * FF) && e->dalloc(e->jw, N * NJ) && e->dalloc(e->raw, N * CC) && e->dalloc(e->rows, (N + HSPARE) * RS) && e->dalloc(e->z, N * DI) && e->dalloc(e->o, std::max<size_t>(N, 2 * PEND) * DI)
        && e->dalloc(e->ba, N * 64) && e->dalloc(e->kq, N * 2 * HKV * D) && e->halloc(e->ids, N * NJ) && e->halloc(e->slots, N * NJ + 2 * (NX + 1)) && e->dalloc(e->G, (N * NJ + 2 * (NX + 1)) * (E / 32) * W) && e->dalloc(e->A, (N + 8) * (2 * HD / 32) * W) && e->dalloc(e->B, (N + 8) * NJ * (FF / 32) * W) && e->dalloc(e->qs, (size_t)HKV * (N + 2) * (D / 2) * 16);
    if (!ok) return fail(e, "out of memory");
    (void)hipMemset(e->done, 0, N * 4); e->token_at.resize(V); for (size_t v = 0; v < V; v++) e->token_at[m->head_row[v]] = (int32_t)v;
    auto bits = [](uint16_t *o, const int8_t *s, int n) { for (int i = 0; i < n; i += 16) { unsigned b = 0; for (int j = 0; j < 16; j++) b |= (unsigned)(s[i + j] < 0) << j; o[i / 16] = (uint16_t)b; } };
    bits(e->sg256, m->sign256, 256); bits(e->sg512, m->sign512, 512); bits(e->sg2048, m->sign2048, 2048); bits(e->sg4096, m->sign4096, 4096);
    for (int k = 0; k < 256; k++) e->grid[k] = t3_grid(k);
    if (pin > 0) for (int l = 0; l < e->layers(); l++) for (int x = 0; x <= NX; x++) { const q4_layer &L = m->layer[l]; const q4_mat *w[3] = { &L.gate[x], &L.up[x], &L.down[x] }; for (int i = 0; i < 3; i++) { e->ex[l * (NX + 1) + x].w[i] = e->at(*w[i]); e->ex[l * (NX + 1) + x].type[i] = w[i]->type; } }
    return e;
}
double q4_preload(q4_engine *e, void (*progress)(void *, size_t, size_t), void *arg) { return e->keep ? e->preload(progress, arg) : 1; }
int q4_usage(q4_engine *e, uint32_t *hits, int set) { const int n = (int)e->hits.size(); if (hits) { if (set) e->hits.assign(hits, hits + n); else std::copy(e->hits.begin(), e->hits.end(), hits); } return n; }
void q4_close(q4_engine *e) {
    if (!e) return;
    if (e->q) { e->wait(); (void)hipStreamDestroy(e->q); }
    for (void *p : e->dmem) (void)hipFree(p);
    for (void *p : e->hmem) (void)hipHostFree(p);
    if (e->registered) (void)hipHostUnregister((void *)e->m.map);
    for (auto *v : { &e->fixed, &e->moving }) for (auto &a : *v) { (void)hipHostUnregister(a.p); free(a.p); }
    delete e;
}
static bool grow_kv(q4_state *s, int need) {
    if (need > s->ctx) return false;
    if (need <= s->cap) return true;
    q4_engine *e = s->e; const int cap = std::min(s->ctx, need <= 1024 ? 1024 : (need + 4095) / 4096 * 4096 + (need % 4096 > 4032 ? 4096 : 0)), blocks = cap / IB + 64; const size_t row = HKV * D; size_t bytes = 0;
    for (int l = 0; l < e->layers(); l++) if (e->m.layer[l].attn) bytes += (cap * (2 * row + ID) + (size_t)blocks * ID) * sizeof(half);
    e->wait(); e->reserve(bytes);
    auto move = [&](auto *&p, size_t to, size_t used) { std::remove_reference_t<decltype(p)> n = nullptr; if (hipMalloc(&n, to * sizeof *p) != hipSuccess) return false; if (p) { if (used && hipMemcpy(n, p, used * sizeof *p, hipMemcpyDeviceToDevice) != hipSuccess) return false; (void)hipFree(p); } p = n; return true; };
    for (int l = 0; l < e->layers(); l++) if (e->m.layer[l].attn)
        if (!move(s->k[l], cap * row, s->pos * row) || !move(s->v[l], cap * row, s->pos * row) || !move(s->ik[l], (size_t)cap * ID, (size_t)s->pos * ID) || !move(s->ip[l], (size_t)blocks * ID, (size_t)(s->pos / IB) * ID)) return false;
    if (!move(s->score, (size_t)e->nmax * blocks, 0)) return false;
    s->cap = cap; return true;
}
void q4_state_reset(q4_state *s) {
    s->pos = 0; s->h = KC - 1; s->pend = 0; s->ph = PH; s->mbase = s->mpos = 0; s->mnext = -1; s->toks.clear(); (void)hipMemsetAsync(s->ple, 0, (size_t)PH * HD * 4, s->e->q);
    for (int l = 0; l < s->e->m.n_layer; l++) if (s->M[l]) { (void)hipMemsetAsync(s->M[l], 0, (size_t)HV * S * S * 4, s->e->q); (void)hipMemsetAsync(s->raw[l], 0, (size_t)(KC - 1) * CC * 4, s->e->q); }
    s->e->wait();
}
q4_state *q4_state_new(q4_engine *e, int ctx, int draft) {
    q4_state *s = new q4_state; s->e = e; s->ctx = ctx; s->draft = draft && e->m.mtp; bool ok = hipMalloc(&s->ple, (size_t)(PH + 2 * PEND + HROWS + e->nmax) * HD * 4) == hipSuccess && hipMalloc(&s->mh, (size_t)MROWS * HD * 4) == hipSuccess;
    for (int l = 0; l < e->m.n_layer && ok; l++) if (!e->m.layer[l].attn)
        ok = hipMalloc(&s->M[l], (size_t)HV * S * S * 4) == hipSuccess && hipMalloc(&s->raw[l], (size_t)HROWS * CC * 4) == hipSuccess && hipMalloc(&s->rows[l], (size_t)(HROWS + HSPARE) * RS * 4) == hipSuccess;
    if (!ok || !grow_kv(s, std::min(ctx, 1024))) { q4_state_free(s); return nullptr; }
    q4_state_reset(s); return s;
}
void q4_state_free(q4_state *s) {
    if (!s) return;
    s->e->wait(); for (void *p : { (void *)s->ple, (void *)s->mh, (void *)s->score }) if (p) (void)hipFree(p);
    for (int l = 0; l < Q4_MAX_LAYERS; l++) for (void *p : { (void *)s->M[l], (void *)s->raw[l], (void *)s->rows[l], (void *)s->k[l], (void *)s->v[l], (void *)s->ik[l], (void *)s->ip[l] }) if (p) (void)hipFree(p);
    delete s;
}
int q4_undoable(const q4_state *s) { return s->pend; }
int q4_rollback(q4_state *s, int pos) {
    const int back = s->pos - pos; if (back < 0 || back > s->pend || (s->draft && std::max(0, pos - 1) < s->mbase)) return -1;
    s->pos = pos; s->h -= back; s->pend -= back; s->ph -= back; s->toks.resize(pos); s->mpos = std::min(s->mpos, std::max(0, pos - 1)); return 0;
}
int q4_state_pos(const q4_state *s) { return s->pos; }
static size_t kv_bytes(int cap) { return ((size_t)cap * (2 * HKV * D + ID) + (size_t)(cap / IB + 64) * ID) * sizeof(half); }      /* of one attention layer */
size_t q4_state_bytes(const q4_state *s) { size_t n = 0; for (int l = 0; l < s->e->layers(); l++) n += s->M[l] ? ((size_t)HV * S * S + (size_t)HROWS * CC + (size_t)(HROWS + HSPARE) * RS) * 4 : kv_bytes(s->cap); return n; }

/* rows of the n-gram table for tokens [p, p + n) of s->toks, unpacked (IQ4_NL: FP16 scale, 32 x 4 bits that index 16 values) */
static bool ngram_rows(const q4_engine *e, const q4_state *s, int p, int n, float *out) {
    static const int8_t val[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 }; const q4_model &m = e->m; bool ok = true;
    std::vector<int64_t> rows((size_t)n * 16);
    for (int t = 0; t < n; t++) {
        uint64_t c[3] = { (uint64_t)s->toks[p + t], (uint64_t)m.eos, (uint64_t)m.eos };
        for (int j = 1; j < 3 && p + t - j >= 0 && s->toks[p + t - j] != m.eos; j++) c[j] = (uint64_t)s->toks[p + t - j];
        const uint64_t two = c[0] * m.ple_mult[0] ^ c[1] * m.ple_mult[1], three = two ^ c[2] * m.ple_mult[2];
        for (int h = 0; h < 16; h++) {
            rows[(size_t)t * 16 + h] = (int64_t)((h < 8 ? two : three) % (uint64_t)m.ple_vocab[h]) + m.ple_offset[h];
            (void)posix_fadvise(m.table_fd, (off_t)(m.table_off + (uint64_t)rows[(size_t)t * 16 + h] * 72), 72, POSIX_FADV_WILLNEED);      /* the disk then reads them at the same time */
        }
    }
    for (int t = 0; t < n; t++) {
        for (int h = 0; h < 16; h++) {
            uint8_t b[72]; ok = pread(m.table_fd, b, 72, (off_t)(m.table_off + (uint64_t)rows[(size_t)t * 16 + h] * 72)) == 72 && ok;
            for (int g = 0; g < 4; g++) { half d; memcpy(&d, b + g * 18, 2); float *o = out + ((size_t)t * 16 + h) * 128 + g * 32; for (int j = 0; j < 16; j++) { o[j] = (float)d * val[b[g * 18 + 2 + j] & 15]; o[16 + j] = (float)d * val[b[g * 18 + 2 + j] >> 4]; } }
        }
    }
    return ok;
}

/* block output that still has to be added to the streams; from(t) = the same for the tokens from t on */
struct Pending { int mode = 0; const float *res = nullptr, *inject = nullptr, *jw = nullptr; Pending from(int t) const { return mode ? Pending{ mode, res + (size_t)t * (mode == 1 ? 1 : NJ) * E, inject + t * HC, jw + t * NJ } : *this; } };
/* xo = x + pending output; also the normed streams as matrix input in A, for tiles of T */
static void add_pending(q4_engine *e, const float *norm, int n, const Pending &p, const float *x, float *xo, int T) {
    if (p.mode == 0) RUN(e, k_mix_in<0>, HC, n, 128, x, xo, nullptr, nullptr, nullptr, norm, e->m.eps, e->y, e->A, T);
    else if (p.mode == 1) RUN(e, k_mix_in<1>, HC, n, 128, x, xo, p.res, p.inject, nullptr, norm, e->m.eps, e->y, e->A, T);
    else RUN(e, k_mix_in<2>, HC, n, 128, x, xo, p.res, p.inject, p.jw, norm, e->m.eps, e->y, e->A, T);
}
template <int F, int T> static void mix_mid(q4_engine *e, int n, const uint8_t *down, bool inject, bool fold) {
    k_mix_mid<F, T><<<dim3((n + 3) / 4 + (inject ? (n + T - 1) / T * HC : 0)), dim3(64), 0, e->q>>>(e->lo, (size_t)((n + 7) / 8 * 8) * LR, n, fold ? e->sg256 : nullptr, e->B, down, e->A, e->inject);
}
/* mixer: adds the pending output, leaves the mixed row as matrix input in A for tiles of T, and in mixed if asked;
 * last = the one before the output matrix, HAD = block size of the transform (0: weights that are not folded) */
template <int HAD> static void mixer(q4_engine *e, const q4_mixer &X, int n, const Pending &p, const float *x, float *xo, int T, bool last, bool fold, float *mixed) {
    const float *norm = e->at(X.norm, HD * 4); const uint8_t *down = e->at(X.down_inject), *up = e->at(X.up); const int T0 = tile_size(n);
    add_pending(e, norm, n, p, x, xo, T0);
    product(e, "mixer down", X.down_inject.type, HD, n, e->A, { { down, LR, e->lo, LR } }, (size_t)((n + 7) / 8 * 8) * LR);
    auto mid = [&]<int F> { switch (T0) { case 1: mix_mid<F, 1>(e, n, down, !last, fold); break; case 2: mix_mid<F, 2>(e, n, down, !last, fold); break; case 3: mix_mid<F, 3>(e, n, down, !last, fold); break; case 4: mix_mid<F, 4>(e, n, down, !last, fold); break; default: mix_mid<F, 8>(e, n, down, !last, fold); } };
    if (X.down_inject.type == Q4_Q8_0) mid.template operator()<Q4_Q8_0>(); else mid.template operator()<Q4_U27_1>();
    e->tick("k_mix_mid");
    product(e, "mixer up", X.up.type, LR, n, e->B, { { up, HD, e->gate, HD } });
    RUN(e, k_mix_out<HAD>, n, 1, 128, e->y, e->gate, mixed, e->sg2048, e->A, T);
}
/* rows for positions pos - (IB - 1) .. pos + n - 1; returns the one of pos */
static const float *rope(const q4_engine *e, float *r, int pos, int n) {
    for (int t = 0; t < n + IB - 1; t++) for (int j = 0; j < RD2; j++) { const double a = (pos + t - (IB - 1)) * pow(e->m.rope_base, -2.0 * j / (2 * RD2)); r[(t * RD2 + j) * 2] = (float)cos(a); r[(t * RD2 + j) * 2 + 1] = (float)sin(a); }
    return r + (IB - 1) * RD2 * 2;
}
/* softmax attention of layer l: input in A, output in res; fill = only the caches are written */
static void attention(q4_engine *e, q4_state *s, int l, int n, int pos, const float *rot, bool fold, bool fill) {
    const q4_layer &L = e->m.layer[l]; const int T = tile_size(n), at = (n + 1) / 2, blocks = (pos + n) / IB; const bool pick = !fill && e->pick >= 0 && (blocks > ITOP || e->pick);      /* up to ITOP blocks: every token is attended to */
    const Part q = { fill ? nullptr : e->at(L.q), 2 * H * D, e->raw, 2 * H * D }, k = { e->at(L.k), HKV * D, e->kq, HKV * D }, v = { e->at(L.v), HKV * D, e->z, HKV * D }, ik = { e->at(L.idx_k), ID, e->kin, ID }, iq = { pick ? e->at(L.idx_q) : nullptr, IH * ID, e->qin, IH * ID };
    if (L.idx_k.type == L.q.type && L.idx_q.type == L.q.type) product(e, "attention in", L.q.type, E, n, e->A, { q, k, v, ik, iq });
    else { product(e, "attention in", L.q.type, E, n, e->A, { q, k, v }); product(e, "attention index", L.idx_k.type, E, n, e->A, { ik }); if (pick) product(e, "attention index", L.idx_q.type, E, n, e->A, { iq }); }
    RUN(e, k_index, pick ? 1 + IH : 1, n, 64, e->kin, e->qin, e->at(L.idx_knorm, ID * 4), e->at(L.idx_qnorm, ID * 4), e->m.eps, rot, s->ik[l], s->ip[l], e->iq, pos);
    RUN(e, k_qk, (fill ? 0 : H) + 2 * HKV, n, 64, e->raw, e->kq, e->z, e->at(L.qnorm, D * 4), e->at(L.knorm, D * 4), e->m.eps, rot, s->k[l], s->v[l], e->qs, pos, 2, at, fill ? H : 0);
    if (fill) return;
    if (pick) {
        const int stride = s->cap / IB + 64;
        RUN(e, k_index_score, (blocks + 63) / 64, n, 64, e->iq, s->ip[l], s->score, pos, stride);
        RUN(e, k_index_pick, n, 1, 256, (const uint32_t *)s->score, e->list, pos, stride);
        e->see("indexer_score", l, s->score, n, blocks, stride); e->see("indexer_list", l, (const float *)e->list, n, ITOP, ITOP);
        RUN(e, k_attn_sel, HKV, n, 256, e->qs, s->k[l], s->v[l], e->list, e->o, pos, at);
    } else RUN(e, k_attn<2>, HKV, at, 256, e->qs, s->k[l], s->v[l], e->o, pos, n, at);
    e->see("attn_pregate", l, e->o, n, H * D, H * D);
    RUN(e, k_attn_out4, H * D / 1024, n, 64, e->o, e->raw, fold ? e->sg4096 : nullptr, e->B, T);
    product(e, "attention out", L.o.type, H * D, n, e->B, { { e->at(L.o), E, e->res, E } });
    e->see("attn_output", l, e->res, n, E, E);
}
/* The products of n tokens with their experts ex: input in A (one token per tile), output in jres by job. With group, jobs
 * that share an expert are computed together; the CPU sorts them, so the GPU must have finished writing ids. */
static void expert_products(q4_engine *e, const Expert *ex, int n, bool fold, bool group) {
    const uint16_t *sign = fold ? e->sg512 : nullptr; const int jobs = n * NJ;
    if (!group) { RUN(e, k_expert_in, jobs, 2 * FF / 64, 256, ex, e->ids, e->A, e->jin, e->grid); RUN(e, k_expert_act, (jobs + 1) / 2, 1, 64, e->jin, sign, e->B, jobs); RUN(e, k_expert_out, jobs, E / 64, 64, ex, e->ids, e->B, e->jres, e->grid); return; }
    std::vector<int> of[NX + 1], tiles[4]; for (int j = 0; j < jobs; j++) of[e->ids[j]].push_back(j);      /* tiles of 1, 2, 4, 8 */
    for (auto &v : of) for (size_t i = 0; i < v.size();) {
        const size_t left = v.size() - i; const int k = left >= 7 ? 3 : left >= 3 ? 2 : left == 2 ? 1 : 0, T = 1 << k;
        for (int t = 0; t < T; t++) tiles[k].push_back(v[std::min(i + t, v.size() - 1)]);
        i += T;
    }
    int *slots[4], *sl = e->slots; for (int k = 0; k < 4; k++) { slots[k] = sl; std::copy(tiles[k].begin(), tiles[k].end(), sl); sl += tiles[k].size(); }
    auto each = [&](auto run) { uint32_t *to = e->G; auto one = [&]<int T>(int k) { const int c = (int)tiles[k].size() / T; if (c) run.template operator()<T>(slots[k], c, to); }; one.template operator()<8>(3); one.template operator()<4>(2); one.template operator()<2>(1); one.template operator()<1>(0); };
    each([&]<int T>(int *s, int c, uint32_t *&to) { k_gather<T><<<dim3(c * (E / 32 / 64)), dim3(64), 0, e->q>>>(e->A, s, NJ, E / 32, to); e->tick("k_gather"); k_group_in<T><<<dim3(c, 2 * FF / 64), dim3(256), 0, e->q>>>(ex, e->ids, s, to, e->jin, e->grid); to += (size_t)c * (E / 32) * chunk_words(T); e->tick(T == 8 ? "experts in, 8" : T == 4 ? "experts in, 4" : T == 2 ? "experts in, 2" : "experts in, 1"); });
    RUN(e, k_expert_act, (jobs + 1) / 2, 1, 64, e->jin, sign, e->B, jobs);
    each([&]<int T>(int *s, int c, uint32_t *&to) { k_gather<T><<<dim3((c * (FF / 32) + 63) / 64), dim3(64), 0, e->q>>>(e->B, s, 1, FF / 32, to); e->tick("k_gather"); k_group_out<T><<<dim3(c, E / 64), dim3(64), 0, e->q>>>(ex, e->ids, s, to, e->jres, e->grid); to += (size_t)c * (FF / 32) * chunk_words(T); e->tick(T == 8 ? "experts out, 8" : T == 4 ? "experts out, 4" : T == 2 ? "experts out, 2" : "experts out, 1"); });
}
/* experts of layer l: input in mixed, and in A for one token per tile */
static Pending experts(q4_engine *e, int l, int n, bool fold) {
    const q4_layer &L = e->m.layer[l];
    if (L.router_f16) RUN(e, k_router<half>, 8, n, 256, e->mixed, e->at((const half *)L.router, NX * E * 2), e->at(L.shared_gate, E * 4), e->ids, e->jw, e->scores, e->done);
    else RUN(e, k_router<float>, 8, n, 256, e->mixed, e->at((const float *)L.router, NX * E * 4), e->at(L.shared_gate, E * 4), e->ids, e->jw, e->scores, e->done);
    Expert *ex = e->ex + l * (NX + 1);
    if (e->keep && !e->frozen && e->here < (int)e->have.size()) { e->wait(); const double t = now(); e->experts(l, e->ids, n * NJ); e->t_read += now() - t; e->tick("(expert reads)"); }
    if (!e->pin && !e->keep) {                   /* copy the experts that were chosen */
        e->wait(); std::vector<bool> have(NX + 1);
        for (int j = 0; j < n * NJ; j++) if (const int i = e->ids[j]; !have[i]) { have[i] = true; const q4_mat *w[3] = { &L.gate[i], &L.up[i], &L.down[i] }; for (int k = 0; k < 3; k++) { ex[i].w[k] = e->at(*w[k]); ex[i].type[k] = w[k]->type; } }
    }
    const bool group = n >= e->group; if (group) e->wait();
    expert_products(e, ex, n, fold, group);
    e->release(); return { 2, e->jres, e->inject, e->jw };
}
static void embed(q4_engine *e, int *tok, int n, float *x) {
    const q4_mat &w = e->m.embd;
    if (e->pin || e->keep) RUN(e, k_embed4, n, 1, 128, tok, e->at(w), x);
    else {                                       /* only the rows in use */
        const size_t rb = row_bytes(Q4_U27_1, E); std::vector<uint8_t> r(n * rb); for (int i = 0; i < n; i++) { memcpy(&r[i * rb], (const uint8_t *)w.w + tok[i] * rb, rb); tok[i] = i; }
        RUN(e, k_embed4, n, 1, 128, tok, e->at(r.data(), r.size()), x); e->wait();
    }
}
/* one pass over at most nmax tokens; leaves the streams in x, and the last experts' output still to be added */
static Pending pass(q4_engine *e, q4_state *s, int n, const float *rot) {
    const q4_model &m = e->m; const int T = tile_size(n); const bool small = n <= PEND; float *mixed = e->trace ? e->mixed : nullptr;
    const int h0 = s->h, pend = s->pend; const bool compact = small && h0 + 8 > HROWS, settle = pend && (!small || pend + n > PEND); const int h = compact ? KC - 1 + pend : h0; Pending p;
    if (s->ph + n > PH + 2 * PEND + HROWS + e->nmax) { (void)hipMemcpyAsync(s->ple, s->ple + (size_t)(s->ph - PH - PEND) * HD, (size_t)(PH + PEND) * HD * 4, hipMemcpyDeviceToDevice, e->q); s->ph = PH + PEND; }
    embed(e, e->tok, n, e->x); e->see("hc_init", -1, e->x, n, HD, HD);
    for (int l = 0; l < m.n_layer; l++) {
        const q4_layer &L = m.layer[l];
        if (l == m.ple_layer || (e->force && l)) {
            if (p.mode) { add_pending(e, e->at(L.mix[0].norm, HD * 4), n, p, e->x, e->x, T); p.mode = 0; e->see("l_last", l - 1, e->x, n, HD, HD); }      /* only for the sum */
            if (e->force) { e->wait(); e->force(e->trace_arg, l, e->x, n); }
        }
        if (l == m.ple_layer) {
            float *hist = s->ple + (size_t)s->ph * HD;
            RUN(e, k_ple_in, n, 1, 128, e->emb, e->A, T);
            product(e, "ngram key, value", m.ple_key.type, E, n, e->A, { { e->at(m.ple_key), HD, e->gate, HD }, { e->at(m.ple_value), E, e->mixed, E } });
            RUN(e, k_ple_gate, HC, n, 128, e->x, e->gate, e->mixed, e->at(m.ple_norm_key, HD * 4), e->at(m.ple_norm_query, HD * 4), e->at(m.ple_norm_conv, HD * 4), m.eps, hist);
            RUN(e, k_ple_conv, HD / 64, n, 64, e->x, hist, e->at(m.ple_conv, HD * 8));
        }
        mixer<1024>(e, L.mix[0], n, p, e->x, e->x, T, false, true, mixed);
        if (l && l != m.ple_layer && !e->force) e->see("l_last", l - 1, e->x, n, HD, HD);
        e->see("hc_inject*", l, e->inject, n, HC, HC); e->see("hc_mixed", l, e->mixed, n, E, E);
        if (!L.attn) {
            if (compact) RUN(e, k_compact, RS / 64, 1, 64, s->raw[l], s->rows[l], h0 - pend - (KC - 1), KC - 1 + pend, KC - 1 + pend);
            float *raw = small ? s->raw[l] + (size_t)h * CC : e->raw, *rows = small ? s->rows[l] + (size_t)h * RS : e->rows, *old = s->rows[l] + (size_t)(h - pend) * RS, *o = e->o; const uint8_t *w = e->at(L.qkvz);
            product(e, "delta-net in", L.qkvz.type, E, n, e->A, { { w, CC, raw, CC }, { w + (size_t)CC * row_bytes(L.qkvz.type, E), DI, e->z, DI }, { e->at(L.beta_alpha), 64, e->ba, 64 } });
            RUN(e, k_gates4, n, 1, 64, e->ba, e->at(L.dt, HV * 4), e->at(L.a, HV * 4), rows);
            RUN(e, k_conv, CC / S, 1, 64, s->raw[l] + (size_t)(h - (KC - 1)) * CC, raw, rows, small ? nullptr : s->raw[l], e->at(L.conv, CC * KC * 4), m.eps, n);
            if (small) { RUN(e, k_recur, S / 64, HV, 64, s->M[l], old, o, pend, n, settle ? 1 : 0); o += (size_t)pend * DI; }
            else { if (settle) RUN(e, k_recur, S / 64, HV, 64, s->M[l], old, o, pend, 0, 1); RUN(e, k_recur, S / 64, HV, 64, s->M[l], rows, o, 0, n, 2); }
            RUN(e, k_gdn_out4, DI / 1024, n, 64, o, e->z, e->at(L.onorm, S * 4), m.eps, e->sg4096, e->B, T);
            product(e, "delta-net out", L.out.type, DI, n, e->B, { { e->at(L.out), E, e->res, E } });
            e->see("linear_attn_out", l, e->res, n, E, E);
        } else attention(e, s, l, n, s->pos, rot, true, false);
        mixer<512>(e, L.mix[1], n, { 1, e->res, e->inject, nullptr }, e->x, e->x, 1, false, true, e->mixed);
        e->see("hc_mixed*2", l, e->mixed, n, E, E);
        p = experts(e, l, n, true);
    }
    if (small) { s->h = h + n; s->pend = settle ? n : pend + n; } else { s->h = KC - 1; s->pend = 0; }
    s->ph += n; return p;
}

/* Draft layer over n rows that start at row p0 of its cache: tokens in mtok, streams in hid. Leaves the scores of the
 * last row in dlog, in the order of the output rows (all = also the rare tokens), and its streams in e->hid; or, with
 * want = false, only fills the cache. */
static void draft_pass(q4_engine *e, q4_state *s, const float *hid, int p0, int n, bool want, bool all) {
    const q4_model &m = e->m; const int l = m.n_layer, fill = want ? n - 1 : n; const q4_layer &L = m.layer[l]; const float *rot = rope(e, e->mrot, p0, n);
    embed(e, e->mtok, n, e->y);
    RUN(e, k_draft_in, HC + 1, n, 128, e->y, hid, e->at(m.mtp_enorm, E * 4), e->at(m.mtp_hnorm, HD * 4), m.eps, e->A, tile_size(n * HC));
    product(e, "draft in", m.mtp_proj.type, 2 * E, n * HC, e->A, { { e->at(m.mtp_proj), E, e->x, E } });
    if (fill) { mixer<0>(e, L.mix[0], fill, {}, e->x, e->x, tile_size(fill), false, false, nullptr); attention(e, s, l, fill, p0, rot, false, true); }
    if (want) {
        float *x = e->x + (size_t)fill * HD;
        mixer<0>(e, L.mix[0], 1, {}, x, x, 1, false, false, nullptr); attention(e, s, l, 1, p0 + fill, rot + (size_t)fill * RD2 * 2, false, false);
        mixer<0>(e, L.mix[1], 1, { 1, e->res, e->inject, nullptr }, x, x, 1, false, false, e->mixed);
        mixer<0>(e, m.mtp_mix, 1, experts(e, l, 1, false), x, e->hid, 1, true, false, nullptr);
        product(e, "draft head", m.head_hi.type, E, 1, e->A, { { e->at(m.head_hi), m.head_hi.out, e->dlog, m.head_hi.out } });
        if (all) product(e, "draft head", m.head_lo.type, E, 1, e->A, { { e->at(m.head_lo), m.head_lo.out, e->dlog + m.head_hi.out, m.head_lo.out } });
    }
    e->release();
}
/* brings the draft layer's cache up to row pos-2 and leaves the last token's streams alone in mh */
static void draft_settle(q4_engine *e, q4_state *s) {
    const int n = s->pos - 1 - s->mpos;
    if (n > 0) { e->wait(); for (int i = 0; i < n; i++) e->mtok[i] = s->toks[s->mpos + 1 + i]; draft_pass(e, s, s->mh + (size_t)(s->mpos - s->mbase) * HD, s->mpos, n, false, false); s->mpos += n; }
    const int r = s->pos - 1 - s->mbase; if (r > 0) { (void)hipMemcpyAsync(s->mh, s->mh + (size_t)r * HD, HD * 4, hipMemcpyDeviceToDevice, e->q); s->mbase += r; }
}
int q4_draft(q4_engine *e, q4_state *s, int32_t next, int k, float p_min, int32_t *out, float *prob) {
    k = std::min(k, s->ctx - s->pos + 1); if (!s->draft || s->pos < 1 || k < 1 || !grow_kv(s, std::min(s->ctx, s->pos + k))) return 0;
    if (s->pos - s->mpos > 8) draft_settle(e, s);
    e->wait(); int p0 = s->mpos, n = s->pos - p0, cnt = 0; const float *hid = s->mh + (size_t)(p0 - s->mbase) * HD; const int hi = e->m.head_hi.out;
    for (int i = 0; i < n - 1; i++) e->mtok[i] = s->toks[p0 + 1 + i];
    e->mtok[n - 1] = next; int32_t last = next;
    while (cnt < k) {
        if (e->prof) { e->wait(); e->t_last = now(); }
        const bool all = e->m.head_row[last] >= hi; const int V = all ? e->m.n_vocab : hi;      /* text of rare tokens tends to go on with them */
        draft_pass(e, s, hid, p0, n, true, all); if (!e->wait()) break;
        const int best = argmax(e->dlog, V); const float p = p_min > 0 || prob ? softmax_at(e->dlog, V, best) : 1;
        if (cnt == 0) s->mpos = s->pos;
        if (p < p_min) break;
        if (prob) prob[cnt] = p;
        out[cnt++] = last = e->token_at[best]; e->mtok[0] = last; p0 += n; n = 1; hid = e->hid;
    }
    s->mnext = next; return cnt;
}
const float *q4_logits(const q4_engine *e) { return e->logits; }

/* A saved state holds what later tokens overwrite: delta-net matrices, the last rows of the histories, and the last
 * token's streams for the draft layer. The attention caches keep their rows, so they are not copied. */
struct Saved { int pos, pend, mpos; };
template <class F> static bool saved_parts(q4_state *s, int h, int ph, const F &copy) {      /* copy(device address, bytes) for each part */
    const size_t rows = KC - 1 + s->pend, from = h - rows; bool ok = true;
    for (int l = 0; l < s->e->m.n_layer; l++) if (s->M[l]) ok = ok && copy(s->M[l], (size_t)HV * S * S * 4) && copy(s->raw[l] + from * CC, rows * CC * 4) && copy(s->rows[l] + from * RS, rows * RS * 4);
    return ok && copy(s->ple + (size_t)(ph - PH - s->pend) * HD, (size_t)(PH + s->pend) * HD * 4) && (!s->draft || copy(s->mh, (size_t)HD * 4));
}
void q4_reserve(q4_engine *e, size_t bytes) { e->wait(); e->reserve(bytes); }
void q4_reads(const q4_engine *e, long *experts, double *expert_s, double *ngram_s) { *experts = e->loaded; *expert_s = e->t_read; *ngram_s = e->t_fwd; }
size_t q4_save_bytes(q4_state *s) { size_t n = sizeof(Saved); saved_parts(s, s->h, s->ph, [&](float *, size_t b) { n += b; return true; }); return n; }
int q4_save(q4_state *s, void *to) {
    q4_engine *e = s->e; if (s->draft && s->pos) draft_settle(e, s);
    if (!e->wait()) return -1;
    const Saved v{ s->pos, s->pend, std::min(s->mpos, std::max(0, s->pos - 1)) }; memcpy(to, &v, sizeof v); uint8_t *p = (uint8_t *)to + sizeof v;
    return saved_parts(s, s->h, s->ph, [&](float *d, size_t b) { const bool ok = hipMemcpy(p, d, b, hipMemcpyDeviceToHost) == hipSuccess; p += b; return ok; }) ? 0 : -1;
}
int q4_restore(q4_state *s, const void *from) {
    Saved v; memcpy(&v, from, sizeof v); if (v.pos > s->pos || !s->e->wait()) return -1;
    s->pos = v.pos; s->pend = v.pend; s->h = KC - 1 + v.pend; s->ph = PH + v.pend; s->mpos = v.mpos; s->mbase = std::max(0, v.pos - 1); s->mnext = -1; s->toks.resize(v.pos); const uint8_t *p = (const uint8_t *)from + sizeof v;
    return saved_parts(s, s->h, s->ph, [&](float *d, size_t b) { const bool ok = hipMemcpy(d, p, b, hipMemcpyHostToDevice) == hipSuccess; p += b; return ok; }) ? 0 : -1;
}
int q4_forward(q4_engine *e, q4_state *s, const int32_t *tok, int n, float *logits, int n_logits) {
    if (n < 1 || !grow_kv(s, s->pos + n)) return -1;
    const q4_model &m = e->m; n_logits = std::min(n_logits, n); if (!logits && n_logits > PEND) return -1;
    const int hi = m.head_hi.out, lo = m.head_lo.out, V = m.n_vocab;
    if (e->prof) { e->wait(); e->t_last = now(); }
    if (s->draft && s->mpos == s->pos && s->pos && tok[0] != s->mnext) s->mpos--;       /* the guess that filled the last row was not taken */
    for (int i = 0; i < n;) {
        int c = std::min(n - i, e->nmax); const int p = s->pos;
        if (!logits && n_logits > 1 && c < n - i) c = std::min(c, std::max(1, n - i - n_logits));      /* the scores that are asked for come from one pass */
        const int nl = std::max(0, i + c - (n - n_logits)); const bool small = c <= PEND;
        if (s->draft && p && (!small || p + c - s->mbase > MROWS)) draft_settle(e, s);
        memcpy(e->tok, tok + i, c * sizeof *tok); s->toks.insert(s->toks.end(), tok + i, tok + i + c); const float *rot = rope(e, e->rot, p, c); { const double t = now(); if (!ngram_rows(e, s, p, c, e->emb)) return -1; e->t_fwd += now() - t; }
        Pending w = pass(e, s, c, rot); s->pos += c; float *x = e->x;
        if (s->draft || e->trace) {              /* the draft layer reads the streams of every token */
            float *to = !s->draft ? x : small ? s->mh + (size_t)(p - s->mbase) * HD : e->hid + HD;
            add_pending(e, e->at(m.head_mix.norm, HD * 4), c, w, x, to, tile_size(c)); w.mode = 0; x = to; e->see("l_last", m.n_layer - 1, x, c, HD, HD);
        }
        for (int t = c - nl; t < c; t += PEND) {
            const int k = std::min(PEND, c - t); float *xt = x + (size_t)t * HD;
            mixer<0>(e, m.head_mix, k, w.from(t), xt, xt, tile_size(k), true, true, e->trace ? e->mixed : nullptr); if (t == 0) e->see("result_norm", -1, e->mixed, k, E, E);
            product(e, "head, 81 levels", m.head_hi.type, E, k, e->A, { { e->at(m.head_hi), hi, e->yh, hi } }); product(e, "head, 27 levels", m.head_lo.type, E, k, e->A, { { e->at(m.head_lo), lo, e->yl, lo } });
            RUN(e, k_scores, (V + 255) / 256, k, 256, e->yh, e->yl, (const int *)e->at(m.head_row, (size_t)V * 4), e->logits, hi, lo);
            if (!e->wait()) return -1;
            if (logits) memcpy(logits + (size_t)(i + t - (n - n_logits)) * V, e->logits, (size_t)k * V * sizeof(float));
            e->release();
        }
        if (s->draft && !small) {                /* fill the draft layer's cache while the streams are here */
            const int from = p ? p - 1 : 0, rows = s->pos - 1 - from; e->wait();
            if (p) (void)hipMemcpyAsync(e->hid, s->mh, HD * 4, hipMemcpyDeviceToDevice, e->q);
            for (int j = 0; j < rows; j++) e->mtok[j] = s->toks[from + 1 + j];
            draft_pass(e, s, e->hid + (p ? 0 : HD), from, rows, false, false);
            (void)hipMemcpyAsync(s->mh, e->hid + (size_t)c * HD, HD * 4, hipMemcpyDeviceToDevice, e->q); s->mbase = s->mpos = s->pos - 1;
        }
        if (!e->wait()) return -1;
        e->release(); i += c;
    }
    return 0;
}

const q4_api *q4_get_api(void) {
    static const q4_api api = { Q4_API_VERSION, q4_open, q4_preload, q4_close, q4_state_new, q4_state_free, q4_state_reset, q4_forward, q4_draft, q4_rollback, q4_save_bytes, q4_save, q4_restore, q4_state_bytes, q4_reserve, q4_reads, q4_usage };
    return &api;
}

/* ------------------------------------------------------------------------------------------------
 * 4. Stand-alone program
 * ---------------------------------------------------------------------------------------------- */
#ifdef AMD_MAIN
static std::vector<int8_t> g_sign;
static q4_mat mat(Gguf &g, const std::string &k) { const Gguf::T &x = g.get(k); return { x.data, (int)x.dim[0], (int)x.dim[1], (int)x.type }; }
static q4_mixer mix(Gguf &g, const std::string &b, const char *down) { return { g.f(b + "norm.weight"), mat(g, b + down), mat(g, b + "up.weight") }; }
static q4_model load(Gguf &g, Gguf &table, const char *table_file) {
    static q4_model m; auto n = [&](const char *k) { return g.num[std::string("qwen4exp.") + k]; }; auto arr = [&](const char *k) -> std::vector<int64_t> & { return g.ints[std::string("qwen4exp.") + k]; };
    if (n("embedding_length") != E || n("hyper_connection.count") != HC || n("hyper_connection.low_rank") != LR || n("expert_count") != NX || n("expert_used_count") != NU || n("expert_feed_forward_length") != FF || n("attention.head_count") != H || n("attention.head_count_kv") != HKV || n("attention.key_length") != D || n("rope.dimension_count") != 2 * RD2
        || n("ssm.group_count") != HK || n("ssm.time_step_rank") != HV || n("ssm.state_size") != S || n("ssm.conv_kernel") != KC || n("attention.indexer.head_count") != IH || n("attention.indexer.key_length") != ID || n("attention.indexer.top_k") != ITOP * IB || n("ple.ngram_size") != 3 || n("ple.heads_per_ngram") != 8 || n("ple.conv_kernel") != 4) { fprintf(stderr, "not a Qwen4-35B-A3B file\n"); exit(1); }
    m.n_layer = (int)(n("block_count") - n("nextn_predict_layers")); m.rope_base = (float)n("rope.freq_base"); m.eps = (float)n("attention.layer_norm_rms_epsilon"); m.map = g.map; m.map_len = g.len; m.map_fd = g.fd;
    m.embd = mat(g, "token_embd.weight"); m.head_hi = mat(g, "output_hi.weight"); m.head_lo = mat(g, "output_lo.weight"); m.head_row = (const int32_t *)g.get("output_inv_perm").data; m.n_vocab = m.embd.out; m.head_mix = mix(g, "output_hc_", "down.weight");
    m.mtp = n("nextn_predict_layers") == 1; if (m.mtp) { const std::string b = "blk." + std::to_string(m.n_layer) + ".nextn."; m.mtp_proj = mat(g, b + "eh_proj.weight"); m.mtp_enorm = g.f(b + "enorm.weight"); m.mtp_hnorm = g.f(b + "hnorm.weight"); m.mtp_mix = mix(g, b + "hc_head_", "down.weight"); }
    m.ple_layer = (int)arr("ple.layers")[0]; const std::string pb = "blk." + std::to_string(m.ple_layer) + ".ple_"; m.eos = (int)n("ple.eos_token_id"); m.ple_key = mat(g, pb + "key.weight"); m.ple_value = mat(g, pb + "value.weight");
    m.ple_norm_key = g.f(pb + "norm_key.weight"); m.ple_norm_query = g.f(pb + "norm_query.weight"); m.ple_norm_conv = g.f(pb + "norm_conv.weight"); m.ple_conv = (const uint16_t *)g.get(pb + "conv1d.weight").data;
    for (int i = 0; i < 3; i++) m.ple_mult[i] = (uint64_t)arr("ple.layer_multipliers")[i];
    for (int i = 0; i < 16; i++) { m.ple_vocab[i] = arr("ple.head_vocab_sizes")[i]; m.ple_offset[i] = arr("ple.head_offsets")[i]; }
    const Gguf::T &t = table.get("per_layer_token_embd.weight"); if (t.type != 20 || t.dim[0] != 128) { fprintf(stderr, "n-gram table: expected IQ4_NL rows of 128\n"); exit(1); }
    m.table_fd = ::open(table_file, O_RDONLY); m.table_off = (uint64_t)((const uint8_t *)t.data - table.map);
    g_sign.assign(g.signs.begin(), g.signs.end()); size_t o = 0; for (int64_t w : g.widths) { (w == 256 ? m.sign256 : w == 512 ? m.sign512 : w == 2048 ? m.sign2048 : m.sign4096) = &g_sign[o]; o += w; }
    for (int l = 0; l < m.n_layer + m.mtp; l++) {
        q4_layer &L = m.layer[l]; const std::string b = "blk." + std::to_string(l) + "."; L.attn = g.t.count(b + "attn_q.weight"); L.mix[0] = mix(g, b + "hc_attn_", "down_inject.weight"); L.mix[1] = mix(g, b + "hc_ffn_", "down_inject.weight");
        if (L.attn) { L.q = mat(g, b + "attn_q.weight"); L.k = mat(g, b + "attn_k.weight"); L.v = mat(g, b + "attn_v.weight"); L.o = mat(g, b + "attn_output.weight"); L.idx_q = mat(g, b + "indexer.q_proj.weight"); L.idx_k = mat(g, b + "indexer.k_proj.weight");
            L.qnorm = g.f(b + "attn_q_norm.weight"); L.knorm = g.f(b + "attn_k_norm.weight"); L.idx_qnorm = g.f(b + "indexer.q_norm.weight"); L.idx_knorm = g.f(b + "indexer.k_norm.weight"); }
        else { L.qkvz = mat(g, b + "attn_qkv_gate.weight"); L.beta_alpha = mat(g, b + "ssm_beta_alpha.weight"); L.out = mat(g, b + "ssm_out.weight"); L.dt = g.f(b + "ssm_dt.bias"); L.a = g.f(b + "ssm_a"); L.onorm = g.f(b + "ssm_norm.weight"); L.conv = g.f(b + "ssm_conv1d.weight"); }
        const Gguf::T &r = g.get(b + "ffn_gate_inp.weight"); L.router = r.data; L.router_f16 = r.type == 1; L.shared_gate = g.f(b + "ffn_gate_inp_shexp.weight");
        /* expert i of a projection sits in the plain stack or in the finer one; the maps give its place, or -1 */
        auto stack = [&](q4_mat *out, const char *name, const char *map) {
            const q4_mat s = mat(g, b + name + "_shexp.weight"); out[NX] = s; const std::string lo = b + name + "_exps.weight", hi = b + name + "_exps_hi.weight"; const bool two = g.t.count(hi); const float *ml = two ? g.f(b + map + "_lo.weight") : nullptr, *mh = two ? g.f(b + map + "_hi.weight") : nullptr;
            for (int i = 0; i < NX; i++) { const bool fine = two && mh[i] >= 0; q4_mat x = mat(g, fine ? hi : lo); const int at = !two ? i : (int)(fine ? mh[i] : ml[i]); x.w = (const uint8_t *)x.w + (size_t)at * x.out * row_bytes(x.type, x.in); out[i] = x; }
        };
        stack(L.gate, "ffn_gate", "ffn_gu_map"); stack(L.up, "ffn_up", "ffn_gu_map"); stack(L.down, "ffn_down", "ffn_down_map");
    }
    return m;
}

struct Trace { std::string dir; int from = 0; };
static void on_trace(void *arg, const char *name, int l, const float *p, int n, int cols, int stride) {
    const Trace &t = *(Trace *)arg; std::string f = name; std::string tail; const bool scaled = !f.empty() && f.back() == '*'; if (scaled) f.pop_back(); if (f.size() > 2 && f.substr(f.size() - 2) == "*2") { f.resize(f.size() - 2); tail = ".2"; }
    if (l >= 0) f += "-" + std::to_string(l);
    if (!strncmp(name, "indexer", 7)) {       /* saved as they are, for tools/oracle/blocks.py */
        std::vector<float> a((size_t)n * stride); (void)hipMemcpy(a.data(), p, a.size() * 4, hipMemcpyDeviceToHost); FILE *o = fopen((t.dir + "/ours_" + f + ".bin").c_str(), "wb"); if (o) { for (int i = 0; i < n; i++) fwrite(&a[(size_t)i * stride], 4, cols, o); fclose(o); } return;
    }
    f += tail; FILE *fp = fopen((t.dir + "/" + f + ".f32").c_str(), "rb"); if (!fp) return;
    std::vector<float> a((size_t)n * stride), g((size_t)n * cols), r((size_t)n * cols); (void)hipMemcpy(a.data(), p, ((size_t)(n - 1) * stride + cols) * 4, hipMemcpyDeviceToHost); fseek(fp, (long)t.from * cols * 4, SEEK_SET); const size_t k = fread(r.data(), 4, r.size(), fp); fclose(fp); if (k != r.size()) return;
    if (scaled) for (float &v : r) v = 2 / (1 + expf(-v));      /* the reference dumps the weights before the sigmoid */
    for (int i = 0; i < n; i++) memcpy(&g[(size_t)i * cols], &a[(size_t)i * stride], cols * 4);
    compare(f.c_str(), l, g.data(), r.data(), g.size());
}

static void on_force(void *arg, int l, float *x, int n) {
    const Trace &t = *(Trace *)arg; const std::string f = t.dir + "/l_last-" + std::to_string(l - 1) + ".f32"; std::vector<float> r((size_t)n * HD); FILE *fp = fopen(f.c_str(), "rb");
    if (!fp || fseek(fp, (long)t.from * HD * 4, SEEK_SET) || fread(r.data(), 4, r.size(), fp) != r.size()) { fprintf(stderr, "cannot read %s\n", f.c_str()); exit(1); }
    fclose(fp); (void)hipMemcpy(x, r.data(), r.size() * 4, hipMemcpyHostToDevice);
}

/* ---- matrix product against plain C on random weights ---- */
KERNEL(64) void k_test_put(const float *x, uint32_t *A, int K, int T) {
    const int n = blockIdx.y, i0 = blockIdx.x * 256, lane = threadIdx.x & 15; if (threadIdx.x > 15) return;
    float v[16]; ld16(x + (size_t)n * K + i0 + lane * 16, v); put(v, lane, column(A, K, T, n, i0), T);
}
static void ref_row(int type, const uint8_t *row, int K, std::vector<float> &w) {     /* one row as numbers */
    for (int j = 0; j < K; j++) {
        const int b = j / 128, i = j % 128;
        if (type == Q4_T3_2) { const uint8_t *q = row + j / 512 * 108; const int s = b % 4; w[j] = t3_grid(q[s]) * trit(q + 12 + 24 * s, q + 4 + 2 * s, i); }
        else if (type == Q4_U27_1) { const uint8_t *q = row + b * 80; w[j] = f16(q) * (9 * trit(q + 4, q + 2, i) + 3 * trit(q + 28, q + 52, i) + trit(q + 56, q + 54, i)); }
        else if (type == Q4_U81_1) { const uint8_t *q = row + b * 108; w[j] = f16(q) * (27 * trit(q + 4, q + 2, i) + 9 * trit(q + 28, q + 52, i) + 3 * trit(q + 56, q + 54, i) + trit(q + 80, q + 104, i)); }
        else if (type == Q4_P5_1) {
            const uint8_t *q = row + b * 40; const int c = i / 32, u = i % 32 / 4, k = i % 4; const uint8_t A = q[8 * c + k], B = q[8 * c + 4 + k]; int f, d = 0; uint64_t h = 0; memcpy(&h, q + 32, 6);
            if (u < 3) f = A & 254; else if (u < 6) f = B & 254; else f = ((A & 1) | (B & 1) << 1 | (int)(h >> (12 * c + 3 * k) & 7) << 2) << 3;
            for (int r = 0; r <= (u < 6 ? u % 3 : u - 6); r++) { d = f * 5 >> 8; f = f * 5 & 255; }
            w[j] = f16(q + 38) * (d - 2);
        } else { const uint8_t *q = row + j / 32 * 34; w[j] = f16(q) * (int8_t)q[2 + j % 32]; }
    }
}
static uint8_t digits(uint64_t r, int base, int n) { int p = 1; for (int i = 0; i < n; i++) p *= base; return (uint8_t)(((r % p) * 256 + p - 1) / p); }
static void random_row(int type, uint8_t *row, int K, Rng &rnd) {
    auto scale = [&](uint8_t *p) { const half d = (half)(rnd.sym() * 0.1f); memcpy(p, &d, 2); };
    for (int b = 0; b < K / 128; b++) {
        if (type == Q4_T3_2) { if (b % 4) continue; uint8_t *q = row + b / 4 * 108; for (int i = 0; i < 4; i++) q[i] = (uint8_t)rnd(); for (int i = 4; i < 108; i++) q[i] = digits(rnd(), 3, i < 12 ? 4 : 5); }
        else if (type == Q4_U27_1 || type == Q4_U81_1) { const int n = type == Q4_U27_1 ? 80 : 108; uint8_t *q = row + b * n; for (int i = 2; i < n; i++) q[i] = digits(rnd(), 3, i < 4 || (i >= 52 && i < 56) || i >= 104 ? 4 : 5); scale(q); }
        else if (type == Q4_P5_1) {
            uint8_t *q = row + b * 40; uint64_t h = 0;
            for (int c = 0; c < 4; c++) for (int k = 0; k < 4; k++) { const int P = (int)((rnd() % 25 * 32 + 24) / 25), a = (int)((rnd() % 125 * 128 + 124) / 125), e = (int)((rnd() % 125 * 128 + 124) / 125); q[8 * c + k] = (uint8_t)(a << 1 | (P & 1)); q[8 * c + 4 + k] = (uint8_t)(e << 1 | (P >> 1 & 1)); h |= (uint64_t)(P >> 2) << (12 * c + 3 * k); }
            memcpy(q + 32, &h, 6); scale(q + 38);
        } else for (int c = 0; c < 4; c++) { uint8_t *q = row + (b * 4 + c) * 34; for (int i = 2; i < 34; i++) q[i] = (uint8_t)rnd(); scale(q); }
    }
}
static bool selftest(q4_engine *e) {
    bool ok = true; Rng rnd; const int R0 = 200, R1 = 64, NM = 8, KM = HD; float *x = nullptr, *y = nullptr; uint8_t *w = nullptr; int *ids = nullptr; Expert *ex = nullptr;
    if (hipHostMalloc(&w, (size_t)2048 * row_bytes(Q4_Q8_0, KM), 0) != hipSuccess || hipHostMalloc(&x, NM * KM * 4, 0) != hipSuccess || hipHostMalloc(&y, (size_t)NM * (NJ * E + 1100) * 4, 0) != hipSuccess || hipHostMalloc(&ids, 64 * 4, 0) != hipSuccess || hipHostMalloc(&ex, sizeof(Expert) * 4, 0) != hipSuccess) return false;
    for (int i = 0; i < NM * KM; i++) x[i] = rnd.sym() * (float)(1 << (i / 640 % 5)) * (i % 97 == 0 ? 4.0f : 1.0f);
    auto reference = [&](int type, int K, int rows, int n, const float *in, int stride, std::vector<double> &ref) {
        ref.assign((size_t)n * rows, 0); std::vector<float> v(K);
        for (int r = 0; r < rows; r++) { ref_row(type, w + (size_t)r * row_bytes(type, K), K, v); for (int t = 0; t < n; t++) { double s = 0; for (int c = 0; c < K; c += 32) { const float *p = in + (size_t)t * stride + c; float m = 0; for (int i = 0; i < 32; i++) m = std::max(m, fabsf(p[i])); const float id = m > 0 ? 127.0f / m : 0.0f, d = m * (1.0f / 127.0f); for (int i = 0; i < 32; i++) s += (double)v[c + i] * d * rintf(p[i] * id); } ref[(size_t)t * rows + r] = s; } }
    };
    for (int type : { Q4_U27_1, Q4_U81_1, Q4_Q8_0 }) for (int K : { LR, E, DI, HD }) {
        if (type == Q4_U81_1 && K != E) continue;
        const int rb = row_bytes(type, K); for (int r = 0; r < R0 + R1; r++) random_row(type, w + (size_t)r * rb, K, rnd);
        std::vector<double> ref; reference(type, K, R0 + R1, NM, x, KM, ref); std::vector<float> first;
        for (int n = 1; n <= NM; n++) {
            float *xk = y + (size_t)NM * 1100; for (int t = 0; t < NM; t++) memcpy(xk + (size_t)t * K, x + (size_t)t * KM, K * 4);
            const int T = tile_size(n); k_test_put<<<dim3(K / 256, NM), dim3(64), 0, e->q>>>(xk, e->A, K, T); const size_t ps = NM * (R0 + R1); const int np = K == HD ? MP : 1; memset(y, 0xff, (size_t)NM * 1100 * 4); product(e, "", type, K, n, e->A, { { w, R0, y, R0 }, { w + (size_t)R0 * rb, R1, y + NM * R0, R1 } }, ps); e->wait();
            for (int p = 1; p < np; p++) for (size_t i = 0; i < ps; i++) y[i] += y[p * ps + i];
            std::vector<float> got((size_t)n * (R0 + R1)); for (int t = 0; t < n; t++) { memcpy(&got[(size_t)t * (R0 + R1)], y + (size_t)t * R0, R0 * 4); memcpy(&got[(size_t)t * (R0 + R1) + R0], y + NM * R0 + (size_t)t * R1, R1 * 4); }
            if (n == 1) first = got; else if (memcmp(first.data(), got.data(), first.size() * 4)) { printf("type %d, %d inputs: %d tokens round differently from 1\n", type, K, n); ok = false; }
            char name[64]; snprintf(name, sizeof name, "type %d, %d inputs, %d tokens", type, K, n); const double err = distance(got.data(), ref.data(), got.size()); if (n == 1 || n == 3 || n == 8 || err > 3e-6) ok &= report(name, err, 3e-6);
        }
    }
    for (int type : { Q4_T3_2, Q4_P5_1, Q4_U27_1, Q4_Q8_0 }) {   /* one token, jobs that all use expert 1 */
        const int ri = row_bytes(type, E), ro = row_bytes(type, FF); for (int j = 0; j < NJ; j++) ids[j] = 1;
        ex[1] = { { w, w + (size_t)FF * ri, w }, { type, type, type }, 0 }; std::vector<double> ref;
        for (int r = 0; r < 2 * FF; r++) random_row(type, w + (size_t)r * ri, E, rnd);
        reference(type, E, 2 * FF, 1, x, KM, ref); k_test_put<<<dim3(E / 256, 1), dim3(64), 0, e->q>>>(x, e->A, E, 1); memset(y, 0xff, (size_t)NJ * 2 * FF * 4); k_expert_in<<<dim3(NJ, 2 * FF / 64), dim3(256), 0, e->q>>>(ex, ids, e->A, y, e->grid); e->wait();
        char name[64]; snprintf(name, sizeof name, "expert in, type %d", type); for (int j = 0; j < NJ; j += NJ - 1) ok &= report(name, distance(y + (size_t)j * 2 * FF, ref.data(), 2 * FF), 3e-6);
        for (int r = 0; r < E; r++) random_row(type, w + (size_t)r * ro, FF, rnd);
        reference(type, FF, E, 1, x, KM, ref); for (int j = 0; j < NJ; j++) k_test_put<<<dim3(FF / 256, 1), dim3(64), 0, e->q>>>(x, e->B + (size_t)j * (FF / 32) * chunk_words(1), FF, 1);
        k_expert_out<<<dim3(NJ, E / 64), dim3(64), 0, e->q>>>(ex, ids, e->B, y, e->grid); e->wait(); snprintf(name, sizeof name, "expert out, type %d", type); for (int j = 0; j < NJ; j += NJ - 1) ok &= report(name, distance(y + (size_t)j * E, ref.data(), E), 3e-6);
    }
    {   /* jobs grouped by expert give the same bits as one by one: 13 tokens, 9 experts of 4 formats, used by 1 to 30 jobs */
        const int n = 13, types[4] = { Q4_T3_2, Q4_P5_1, Q4_U27_1, Q4_Q8_0 }; std::vector<float> a((size_t)n * NJ * E), b(a.size());
        const size_t in = (size_t)row_bytes(Q4_Q8_0, E) * 2 * FF, one = in + (size_t)row_bytes(Q4_Q8_0, FF) * E; void *v = nullptr; if (hipHostMalloc(&v, 9 * one, 0) != hipSuccess) return false;
        for (int i = 0; i < 9; i++) {
            const int ty = types[i % 4]; uint8_t *q = (uint8_t *)v + i * one; ex[i] = { { q, q + (size_t)FF * row_bytes(ty, E), q + in }, { ty, ty, ty }, 0 };
            for (int r = 0; r < 2 * FF; r++) random_row(ty, q + (size_t)r * row_bytes(ty, E), E, rnd);
            for (int r = 0; r < E; r++) random_row(ty, q + in + (size_t)r * row_bytes(ty, FF), FF, rnd);
        }
        for (int j = 0; j < n * NJ; j++) e->ids[j] = j % 4 == 3 ? 0 : (int)(rnd() % 9);
        for (int t = 0; t < n; t++) k_test_put<<<dim3(E / 256, 1), dim3(64), 0, e->q>>>(x + (size_t)(t % NM) * KM + t / NM, e->A + (size_t)t * (E / 32) * chunk_words(1), E, 1);
        for (int g = 0; g < 2; g++) { (void)hipMemsetAsync(e->jres, 0xff, a.size() * 4, e->q); e->wait(); expert_products(e, ex, n, true, g); e->wait(); if (hipMemcpy(g ? b.data() : a.data(), e->jres, a.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) ok = false; }
        double sum = 0; for (float v : a) sum += fabs((double)v); const bool same = !memcmp(a.data(), b.data(), a.size() * 4) && std::isfinite(sum) && sum > 0; ok &= same; printf("%-44s %s\n", "experts grouped, same bits as one by one", same ? "ok" : "DIFFERENT"); (void)hipHostFree(v);
    }
    for (void *p : { (void *)w, (void *)x, (void *)y, (void *)ids, (void *)ex }) (void)hipHostFree(p);
    return ok;
}
/* greedy generation, with k drafted tokens per pass */
static void generate(const Gguf &g, q4_engine *e, q4_state *s, const std::vector<int32_t> &prompt, int count, int k, float p_min, bool show) {
    const int V = e->m.n_vocab; double a = now(); auto must = [](int rc) { if (rc) { fprintf(stderr, "engine error\n"); exit(1); } }; must(q4_forward(e, s, prompt.data(), (int)prompt.size(), nullptr, 1));
    int32_t next = argmax(q4_logits(e), V); double b = now(), td = 0, tv = 0; printf("prompt %zu tokens: %.1f tok/s\n", prompt.size(), prompt.size() / (b - a)); std::vector<int32_t> out; std::vector<long> tried(k + 1), hit(k + 1); long passes = 0, read = e->loaded; a = b;
    while ((int)out.size() < count && next != 248046) {
        int32_t t[PEND]; t[0] = next; const double t0 = now(); const int d = k ? q4_draft(e, s, next, k, p_min, t + 1, nullptr) : 0, p = s->pos; const double t1 = now();
        must(q4_forward(e, s, t, d + 1, nullptr, d + 1)); const float *l = q4_logits(e); int ok = 0; out.push_back(next);
        for (;; ok++) { next = argmax(l + (size_t)ok * V, V); if (ok < d) tried[ok]++; if (ok == d || next != t[ok + 1]) break; hit[ok]++; out.push_back(next); }
        if (ok < d) must(q4_rollback(s, p + 1 + ok));
        td += t1 - t0; tv += now() - t1; passes++;
    }
    b = now(); printf("generated %zu tokens in %.2f s: %.2f tok/s; %ld passes, draft %.1f ms, check %.1f ms, %.2f tokens per pass; %ld experts read; accepted", out.size(), b - a, out.size() / (b - a), passes, td / passes * 1e3, tv / passes * 1e3, (double)out.size() / passes, e->loaded - read);
    for (int i = 0; i < k; i++) printf(" %.0f%%", tried[i] ? 100.0 * hit[i] / tried[i] : 0); printf("\n");
    if (show) { std::string x; for (int32_t i : out) x += text(g, i); printf("----\n%s\n----\n", x.c_str()); }
    out.resize(std::min<size_t>(out.size(), count)); unsigned h = 0; for (int32_t i : out) h = h * 1000003u + (unsigned)i; printf("output hash %08x\n", h);
}
int main(int argc, char **argv) {
    const char *model = nullptr, *table = nullptr, *trace = nullptr, *tokens = nullptr, *out = nullptr; const char *usage = nullptr; int group = 8, starve = -1, batch = 128, ctx = 4096, chunk = 0, pin = 1, gen = 0, last = 0, reps = 1; std::vector<int> draft; float p_min = 0; int pick = 0; bool show = false, test = false, force = false, bench = false, live = false, pre = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i]; auto next = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
        if (a == "--trace") trace = next(); else if (a == "--tokens") tokens = next(); else if (a == "--logits") out = next(); else if (a == "--group") group = atoi(next()); else if (a == "--starve") starve = atoi(next()); else if (a == "--usage") usage = next(); else if (a == "--batch") batch = atoi(next()); else if (a == "--chunk") chunk = atoi(next()); else if (a == "--ctx") ctx = atoi(next()); else if (a == "--test") test = true; else if (a == "--gen") gen = atoi(next()); else if (a == "--draft") draft.push_back(atoi(next())); else if (a == "--pmin") p_min = atof(next()); else if (a == "--show") show = true; else if (a == "--pick") pick = 1; else if (a == "--dense") pick = -1; else if (a == "--last") last = atoi(next()); else if (a == "--repeat") reps = atoi(next()); else if (a == "--copy") pin = 0; else if (a == "--force") force = true; else if (a == "--keep") pin = -1; else if (a == "--bench") bench = true; else if (a == "--live") live = true; else if (a == "--preload") pre = true; else if (!model) model = argv[i]; else table = argv[i];
    }
    if (!model || !table) { printf("usage: %s MODEL.gguf TABLE.gguf [--test] [--copy] [--batch N] [--ctx N] [--tokens FILE [--trace DIR] [--logits FILE [--last N]] [--chunk N] [--gen N [--draft K]... [--pmin P] [--show]]] [--bench]\n", argv[0]); return 1; }
    setvbuf(stdout, nullptr, _IOLBF, 0); Gguf g, t; if (!g.open(model) || !t.open(table)) return 1;
    const q4_model m = load(g, t, table); const long av0 = meminfo("MemAvailable"); const double t0 = now(); char err[256] = "";
    q4_engine *e = q4_open(&m, batch, pin, err, sizeof err); if (!e) { fprintf(stderr, "%s\n", err); return 1; }
    q4_state *s = q4_state_new(e, ctx, gen > 0); if (!s) { fprintf(stderr, "out of memory\n"); return 1; }
    printf("opened in %.2f s, %.1f%% of the file in 2 MB pages; available memory %ld -> %ld MiB\n", now() - t0, e->huge * 100, av0, meminfo("MemAvailable"));
    e->group = group; std::vector<uint32_t> hits((size_t)q4_usage(e, nullptr, 0));
    if (usage) if (FILE *f = fopen(usage, "rb")) { if (fread(hits.data(), 4, hits.size(), f) == hits.size()) q4_usage(e, hits.data(), 1); fclose(f); }
    if (pre) { const double a = now(), f = q4_preload(e, nullptr, nullptr); printf("loaded %.1f%% of the experts in %.1f s; available memory %ld MiB\n", f * 100, now() - a, meminfo("MemAvailable")); }
    if (starve >= 0) {      /* only this many areas of experts stay, and no memory can be had beyond the last reserve */
        while ((int)e->moving.size() > starve) { e->clock++; if (!e->shed()) break; }
        e->full = true; q4_engine::pretend = (size_t)2300 << 20; printf("%zu areas of experts, %d experts left\n", e->moving.size(), e->here);
    }
    if (test && !selftest(e)) { printf("self-test FAILED\n"); return 1; }
    e->pick = pick;
    if (gen) {
        const std::vector<int32_t> v = read_tokens(tokens); if (draft.empty()) draft = { 0 };
        for (int r = 0; r < reps; r++) for (int k : draft) { q4_state_reset(s); s->draft = k > 0 && m.mtp; printf("-- %d drafted tokens per pass\n", k); generate(g, e, s, v, gen, std::min(k, PEND - 1), p_min, show); }
    } else if (tokens && last) {                 /* long texts: only the last scores */
        const std::vector<int32_t> v = read_tokens(tokens); const int n = (int)v.size(), c = chunk ? chunk : last, rest = n - last; std::vector<float> lg((size_t)last * m.n_vocab); e->prof = bench; const long read = e->loaded; e->t_read = e->t_fwd = 0; const double a = now(); if (rest && q4_forward(e, s, v.data(), rest, nullptr, 1)) return 1;
        printf("%d tokens in %.1f s, %ld experts read in %.2f s, n-gram rows in %.2f s\n", rest, now() - a, e->loaded - read, e->t_read, e->t_fwd); if (bench) { e->prof = false; std::sort(e->ps.begin(), e->ps.end(), [](auto &x, auto &y) { return x.t > y.t; }); for (auto &p : e->ps) printf("    %-18s %5ld x %8.1f us = %8.1f ms\n", p.k, p.n, p.t / p.n * 1e6, p.t * 1e3); } Trace tr{ trace ? trace : "", 0 }; if (trace) { e->trace = on_trace; e->trace_arg = &tr; if (force) e->force = on_force; }
        for (int i = 0; i < last; i += c) if (tr.from = i, q4_forward(e, s, &v[rest + i], std::min(c, last - i), &lg[(size_t)i * m.n_vocab], std::min(c, last - i))) return 1;
        if (out) { FILE *f = fopen(out, "wb"); fwrite(lg.data(), 4, lg.size(), f); fclose(f); printf("logits of the last %d of %d tokens -> %s\n", last, n, out); }
    } else if (tokens && !bench) {
        std::vector<int32_t> v = read_tokens(tokens); const int n = (int)v.size(), c = chunk ? chunk : n; std::vector<float> lg((size_t)n * m.n_vocab); Trace tr{ trace ? trace : "", 0 }; if (trace) { e->trace = on_trace; e->trace_arg = &tr; if (force) e->force = on_force; }
        for (int i = 0; i < n; i += c) { tr.from = i; if (q4_forward(e, s, &v[i], std::min(c, n - i), &lg[(size_t)i * m.n_vocab], std::min(c, n - i))) { fprintf(stderr, "forward failed\n"); return 1; } }
        if (out) { FILE *f = fopen(out, "wb"); fwrite(lg.data(), 4, lg.size(), f); fclose(f); printf("logits of %d tokens -> %s\n", n, out); }
    }
    if (bench) {                                 /* the same tokens every time; in copy mode the first round collects their weights */
        const std::vector<int32_t> v = tokens ? read_tokens(tokens) : std::vector<int32_t>{ 760, 23117, 308, 552, 5000, 314, 264, 4471, 628, 381, 23424, 303, 1925, 440, 307, 1433 };
        for (int k : { 1, 2, 3, 4, 8 }) {
            const int total = k == 3 ? 9 : 8; std::vector<double> ms; double fwd = 0;
            for (int r = 0; r < 14; r++) { q4_state_reset(s); e->frozen = e->keep && r > 0 && !live; e->t_fwd = 0; const double a = now(); for (int i = 0; i < total; i += k) if (q4_forward(e, s, &v[i], k, nullptr, k)) return 1; if (r > 3) { ms.push_back((now() - a) * 1e3 / (total / k)); fwd += e->t_fwd; } }
            std::sort(ms.begin(), ms.end()); printf("batches of %d: %.2f ms per pass (fastest %.2f; host work in it %.2f) = %.1f tok/s\n", k, ms[ms.size() / 2], ms[0], fwd * 1e3 / ms.size() / (total / k), k * 1e3 / ms[ms.size() / 2]);
            if (k == 2 || k == 3 || k == 8) continue;
            q4_state_reset(s); e->prof = true; e->ps.clear(); const double a = now(); q4_forward(e, s, v.data(), k, nullptr, k); const double b = now(); e->prof = false; std::sort(e->ps.begin(), e->ps.end(), [](auto &x, auto &y) { return x.t > y.t; });
            printf("  one kernel at a time, %d tokens: %.1f ms\n", k, (b - a) * 1e3); for (auto &p : e->ps) printf("    %-18s %5ld x %8.1f us = %7.2f ms\n", p.k, p.n, p.t / p.n * 1e6, p.t * 1e3);
        }
        size_t b = 0; for (auto *v : { &e->fixed, &e->moving }) for (auto &a : *v) b += a.at; printf("weights in use: %.2f GB, %ld experts\n", b / 1e9, e->loaded);
    }
    if (usage) if (FILE *f = fopen(usage, "wb")) { q4_usage(e, hits.data(), 0); fwrite(hits.data(), 4, hits.size(), f); fclose(f); }
    q4_state_free(s); q4_close(e); return 0;
}
#endif
