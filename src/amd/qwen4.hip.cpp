/* AMD iGPU backend (HIP, RDNA3, wave64) for Qwen4-35B-A3B with T-Qwen4 weights.
 *
 *  1. weight formats and the matrix product
 *  2. kernels
 *  3. host side
 *  4. with -DAMD_MAIN: a program that tests and times the backend by itself
 */
#include "qwen4.h"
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
static int tile_size(int n) { return n == 1 ? 1 : n == 2 ? 2 : n <= 4 ? 4 : 8; }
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
/* Matrix product: a group of C waves computes 64 rows for one tile of T tokens; every wave takes a slice of the inputs */
struct Rows { const uint8_t *w[3]; float *y[3]; int ld[3], end[3], rows[3]; };     /* up to three matrices of one format with the same input; end = running count of row blocks */
template <int F, int T, int C> KERNEL(C * 64) void k_mat(Rows m, int K, const uint32_t *A, const float *grid) {
    __shared__ float part[C][T][64];
    const int rb = blockIdx.y, i = rb < m.end[0] ? 0 : rb < m.end[1] ? 1 : 2, lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), nb = K / 128 / C;
    const int r = (rb - (i ? m.end[i - 1] : 0)) * 64 + lane, rc = min(r, m.rows[i] - 1);
    const SCALAR_MEM uint32_t *a = (const SCALAR_MEM uint32_t *)(uintptr_t)(A + ((size_t)blockIdx.x * (K / 32) + (size_t)wv * nb * 4) * chunk_words(T));
    Sums<T> s; s.zero(); row_part<F, T>(s, m.w[i] + (size_t)rc * row_bytes(F, K), wv * nb, nb, a, grid);
    float *y = m.y[i] + (size_t)blockIdx.x * T * m.ld[i] + r;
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
/* x += output of the last block, weighted for each stream; y = rmsnorm(x) * w per stream; A = quantized y.
 * MODE 0: nothing to add, 1: res = one row per token, 2: res = one row per expert job, weights in jw */
template <int MODE> KERNEL(128) void k_mix_in(float *x, const float *res, const float *inject, const float *jw, const float *w, float eps, float *y, uint32_t *A, int T) {
    const int s = blockIdx.x, n = blockIdx.y, id = threadIdx.x, lane = id & 63, i0 = id * 16; __shared__ float part[2]; float v[16], *px = x + ((size_t)n * HC + s) * E + i0; ld16(px, v);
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
/* mixer bottleneck (four tokens per wave) and the weights of the block's output for each stream */
KERNEL(64) void k_mix_mid(const float *lo, int ld, int N, const uint16_t *sign, float *inject, uint32_t *A, int T) {
    const int lane = threadIdx.x & 15, n = blockIdx.x * 4 + (threadIdx.x >> 4), m = min(n, N - 1); float v[16]; ld16(lo + (size_t)m * ld + lane * 16, v);
    for (int i = 0; i < 16; i++) v[i] = silu(v[i] * (1.0f / HC));
    flip(v, sign[lane]); had<256>(v, lane);
    uint32_t *a = column(A, LR, T, m, 0);
    if (n < N) { put(v, lane, a, T); if (ld > LR && lane < HC) inject[n * HC + lane] = 2.0f * sigmoid(lo[(size_t)n * ld + LR + lane] * (1.0f / HC)); } else put(v, lane, a, T);      /* the spare lanes repeat the last token */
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

/* expert choice: the NU largest of 256 scores, their softmax weights relative to each other, and the gate of the shared expert */
template <class W> KERNEL(1024) void k_router(const float *x, const W *w, const float *shared, int *ids, float *jw) {
    const int n = blockIdx.x, id = threadIdx.x, lane = id & 63, wv = id >> 6; __shared__ float score[NX], top[NU];
    float v[32]; const float *p = x + (size_t)n * E + lane * 32; for (int i = 0; i < 32; i++) v[i] = p[i];
    for (int e = 0; e < 16; e++) {
        const W *q = w + (size_t)(wv * 16 + e) * E + lane * 32; float s = 0;
#pragma unroll
        for (int i = 0; i < 32; i++) s = __builtin_fmaf((float)q[i], v[i], s);
        s = wsum(s); if (lane == 0) score[wv * 16 + e] = s;
    }
    if (wv == 0) { float s = 0; for (int i = 0; i < 32; i++) s = __builtin_fmaf(shared[lane * 32 + i], v[i], s); s = wsum(s); if (lane == 0) { ids[n * NJ + NU] = NX; jw[n * NJ + NU] = sigmoid(s); } }
    __syncthreads();
    int rank = NU;
    if (id < NX) { const float me = score[id]; rank = 0; for (int i = 0; i < NX; i++) rank += score[i] > me || (score[i] == me && i < id); if (rank < NU) { top[rank] = me; ids[n * NJ + rank] = id; } }
    __syncthreads();
    if (id < NU) { float sum = 0; for (int i = 0; i < NU; i++) sum += expf(top[i] - top[0]); jw[n * NJ + id] = expf(top[id] - top[0]) / sum; }
}
KERNEL(64) void k_expert_act(const float *y, const uint16_t *sign, uint32_t *B, int jobs) {      /* two jobs per wave */
    const int lane = threadIdx.x & 31, job = min((int)(blockIdx.x * 2 + (threadIdx.x >> 5)), jobs - 1); const float *p = y + (size_t)job * 2 * FF + lane * 16; float v[16], u[16]; ld16(p, v); ld16(p + FF, u);
    for (int i = 0; i < 16; i++) v[i] = silu(v[i]) * u[i];
    flip(v, sign[lane]); had<512>(v, lane); put(v, lane, B + (size_t)job * (FF / 32) * chunk_words(1), 1);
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
    flip(v, sign[b * 64 + lane]); had<1024>(v, lane); put(v, lane, column(A, H * D, T, n, b * 1024), T);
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
#include <map>
#include <thread>
static constexpr int PEND = AMD_MAX_PEND, HROWS = 24, HSPARE = 2;      /* as in amd.hip.cpp: history rows of small batches */
static constexpr int PH = 9;                     /* rows before the current one that the n-gram convolution reads */
struct q4_engine {
    q4_model m; int nmax = 0; bool pin = false, registered = false; const uint8_t *dev = nullptr; double huge = 0; hipStream_t q = nullptr;
    uint8_t *stage = nullptr; size_t stage_cap = 0, stage_at = 0;                    /* pin = 0: copies of the weights in use */
    bool keep = false, frozen = false; std::map<const void *, const void *> kept;                               /* benchmarks: copies stay; frozen = every expert in use is there already */
    uint16_t *sg256 = nullptr, *sg512 = nullptr, *sg2048 = nullptr, *sg4096 = nullptr; float *grid = nullptr; Expert *ex = nullptr;
    int *tok = nullptr; float *rot = nullptr, *emb = nullptr, *logits = nullptr;     /* host visible */
    float *x = nullptr, *y = nullptr, *lo = nullptr, *gate = nullptr, *mixed = nullptr, *inject = nullptr, *res = nullptr, *jres = nullptr, *jin = nullptr, *jw = nullptr, *raw = nullptr, *rows = nullptr, *z = nullptr, *o = nullptr, *ba = nullptr, *kq = nullptr;
    int *ids = nullptr; uint32_t *A = nullptr, *B = nullptr, *qs = nullptr; std::vector<void *> dmem, hmem;
    bool prof = false; double t_last = 0, t_fwd = 0; struct P { const char *k; double t; long n; }; std::vector<P> ps;
    void (*trace)(void *, const char *, int, const float *, int, int, int) = nullptr; void *trace_arg = nullptr;
    void (*force)(void *, int, float *, int) = nullptr;      /* tests: replaces the streams before layer l */

    /* keep: weights are copied when first used, into areas of 2 MB pages that grow while at least 2 GB of memory stay free.
     * Experts have their own areas. */
    struct Area { uint8_t *p; size_t cap, at; }; std::vector<Area> fixed, moving; std::vector<uint8_t> have; long dropped = 0, loaded = 0;
    static size_t available() { FILE *f = fopen("/proc/meminfo", "r"); char k[64]; long v = 0; while (f && fscanf(f, "%63s %ld kB", k, &v) >= 1) if (!strcmp(k, "MemAvailable:")) break; if (f) fclose(f); return (size_t)v << 10; }
    bool grow(std::vector<Area> &to, size_t bytes) {
        constexpr size_t P = 2 << 20; const size_t cap = (std::max<size_t>(bytes, 128 << 20) + P - 1) / P * P; if (available() < cap + ((size_t)2300 << 20)) return false;
        void *v = nullptr; if (posix_memalign(&v, P, cap)) return false;
        (void)madvise(v, cap, MADV_HUGEPAGE); for (size_t i = 0; i < cap; i += 4096) ((volatile uint8_t *)v)[i] = 0;
        if (hipHostRegister(v, cap, hipExtHostRegisterCoarseGrained) != hipSuccess) { free(v); return false; }
        to.push_back({ (uint8_t *)v, cap, 0 }); return true;
    }
    static const uint8_t *place(Area &a, const void *p, size_t bytes) { uint8_t *d = a.p + a.at; void *g = nullptr; memcpy(d, p, bytes); a.at += (bytes + 255) & ~(size_t)255; return hipHostGetDevicePointer(&g, d, 0) == hipSuccess ? (const uint8_t *)g : nullptr; }
    const uint8_t *keep_fixed(const void *p, size_t bytes) {
        for (Area &a : fixed) if (a.cap - a.at >= bytes + 256) return place(a, p, bytes);
        if (!grow(fixed, bytes + 256)) { fprintf(stderr, "AMD backend: not enough free memory for the weights\n"); exit(1); }
        return place(fixed.back(), p, bytes);
    }
    /* An expert's three matrices lie together. An expert that finds no room takes the place of the one of the same size
     * that was not used for the longest time; this happens after wait(), so only the experts of this call are in use. */
    std::vector<uint32_t> used; uint32_t clock = 0;
    size_t expert_bytes(int l, int x, int k) const { const q4_layer &L = m.layer[l]; const q4_mat &w = k == 0 ? L.gate[x] : k == 1 ? L.up[x] : L.down[x]; return ((size_t)w.out * row_bytes(w.type, w.in) + 255) & ~(size_t)255; }
    size_t expert_bytes(int l, int x) const { return expert_bytes(l, x, 0) + expert_bytes(l, x, 1) + expert_bytes(l, x, 2); }
    const uint8_t *room(size_t bytes) {
        for (size_t i = moving.size() > 2 ? moving.size() - 2 : 0; i < moving.size(); i++) if (moving[i].cap - moving[i].at >= bytes) { const uint8_t *p = moving[i].p + moving[i].at; moving[i].at += bytes; return p; }
        if (full || !grow(moving, bytes)) { full = true; return nullptr; }
        moving.back().at = bytes; return moving.back().p;
    }
    bool full = false; std::vector<const uint8_t *> host;        /* where each expert was copied to */
    void fill(int l, int x, const uint8_t *to) {
        const q4_layer &L = m.layer[l]; const q4_mat *w[3] = { &L.gate[x], &L.up[x], &L.down[x] }; const int i = l * (NX + 1) + x; void *g = nullptr; host[i] = to;
        if (hipHostGetDevicePointer(&g, (void *)to, 0) != hipSuccess) { fprintf(stderr, "AMD backend: no device address\n"); exit(1); }
        for (int k = 0; k < 3; k++) { memcpy((void *)to, w[k]->w, (size_t)w[k]->out * row_bytes(w[k]->type, w[k]->in)); ex[i].w[k] = (const uint8_t *)g; ex[i].type[k] = w[k]->type; const size_t n = expert_bytes(l, x, k); to += n; g = (uint8_t *)g + n; }
        have[i] = 1;
    }
    void experts(int l, const int *ids, int count) {     /* makes the experts of layer l named in ids available */
        clock++; for (int j = 0; j < count; j++) used[l * (NX + 1) + ids[j]] = clock;
        for (int j = 0; j < count; j++) {
            const int i = l * (NX + 1) + ids[j]; if (have[i]) continue;
            const size_t n = expert_bytes(l, ids[j]); const uint8_t *p = room(n);
            if (!p) {
                int old = -1; for (int v = 0; v < (int)have.size(); v++) if (have[v] && used[v] != clock && (old < 0 || used[v] < used[old]) && expert_bytes(v / (NX + 1), v % (NX + 1)) == n) old = v;
                if (old < 0) { fprintf(stderr, "AMD backend: not enough free memory for the experts of one layer\n"); exit(1); }
                have[old] = 0; p = host[old]; dropped++;
            }
            fill(l, ids[j], p); loaded++;
        }
    }
    /* loads all experts, or as many as fit, and the other weights; returns the share of the experts */
    double preload() {
        for (int l = 0; l < m.n_layer; l++) { const q4_layer &L = m.layer[l]; for (const q4_mat *w : { &L.mix[0].down_inject, &L.mix[0].up, &L.mix[1].down_inject, &L.mix[1].up, &L.qkvz, &L.beta_alpha, &L.out, &L.q, &L.k, &L.v, &L.o }) if (w->w) (void)at(*w); }
        (void)at(m.embd); (void)at(m.head_hi); (void)at(m.head_lo);
        struct Job { int l, x; const uint8_t *to; }; std::vector<Job> jobs; const int all = m.n_layer * (NX + 1);
        for (int x = NX; x >= 0; x--) for (int l = 0; l < m.n_layer; l++) if (!have[l * (NX + 1) + x]) if (const uint8_t *p = room(expert_bytes(l, x))) jobs.push_back({ l, x, p });
        std::sort(jobs.begin(), jobs.end(), [&](const Job &a, const Job &b) { return m.layer[a.l].gate[a.x].w < m.layer[b.l].gate[b.x].w; });
        std::vector<std::thread> th; std::atomic<size_t> next{ 0 }; for (int t = 0; t < 6; t++) th.emplace_back([&] { for (size_t i; (i = next++) < jobs.size();) fill(jobs[i].l, jobs[i].x, jobs[i].to); });
        for (auto &t : th) t.join();
        int n = 0; for (uint8_t h : have) n += h; return (double)n / all;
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
struct q4_state {
    q4_engine *e; int ctx = 0, cap = 0, pos = 0, h = KC - 1, pend = 0, ph = PH;      /* h, pend: see amd_state; ph = next row of the n-gram history */
    float *M[Q4_MAX_LAYERS]{}, *raw[Q4_MAX_LAYERS]{}, *rows[Q4_MAX_LAYERS]{}, *ple = nullptr; half *k[Q4_MAX_LAYERS]{}, *v[Q4_MAX_LAYERS]{}; std::vector<int32_t> toks;
};
#define RUN(e, name, gx, gy, wg, ...) do { name<<<dim3(gx, gy), dim3(wg), 0, (e)->q>>>(__VA_ARGS__); (e)->tick(#name); } while (0)

/* product of up to three matrices of one format with the quantized input A; the wave count per group follows the row length */
template <int F, int C> static void product_t(q4_engine *e, int n, const Rows &m, int K, const uint32_t *A) {
    const int T = tile_size(n); const dim3 g((n + T - 1) / T, m.end[2]);
    switch (T) { case 1: k_mat<F, 1, C><<<g, dim3(C * 64), 0, e->q>>>(m, K, A, nullptr); break; case 2: k_mat<F, 2, C><<<g, dim3(C * 64), 0, e->q>>>(m, K, A, nullptr); break;
    case 4: k_mat<F, 4, C><<<g, dim3(C * 64), 0, e->q>>>(m, K, A, nullptr); break; default: k_mat<F, 8, C><<<g, dim3(C * 64), 0, e->q>>>(m, K, A, nullptr); }
}
struct Part { const uint8_t *w; int rows; float *y; int ld; };
static void product(q4_engine *e, const char *what, int type, int K, int n, const uint32_t *A, std::initializer_list<Part> ps) {
    Rows m{}; int end = 0, i = 0; for (const Part &p : ps) { m.w[i] = p.w; m.y[i] = p.y; m.ld[i] = p.ld; m.rows[i] = p.rows; m.end[i++] = end += (p.rows + 63) / 64; }
    for (; i < 3; i++) m.end[i] = end;
    if (type == Q4_U81_1) product_t<Q4_U81_1, 4>(e, n, m, K, A);
    else if (type == Q4_Q8_0) { if (K == LR) product_t<Q4_Q8_0, 1>(e, n, m, K, A); else if (K == E) product_t<Q4_Q8_0, 4>(e, n, m, K, A); else if (K == DI) product_t<Q4_Q8_0, 8>(e, n, m, K, A); else product_t<Q4_Q8_0, 16>(e, n, m, K, A); }
    else { if (K == LR) product_t<Q4_U27_1, 1>(e, n, m, K, A); else if (K == E) product_t<Q4_U27_1, 4>(e, n, m, K, A); else if (K == DI) product_t<Q4_U27_1, 8>(e, n, m, K, A); else product_t<Q4_U27_1, 16>(e, n, m, K, A); }
    e->tick(what);
}

q4_engine *q4_open(const q4_model *m, int max_batch, int pin, char *err, size_t cap) {
    auto fail = [&](q4_engine *e, const char *msg) -> q4_engine * { snprintf(err, cap, "AMD backend: %s", msg); q4_close(e); return nullptr; };
    int nd = 0; if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) return fail(nullptr, "no HIP device");
    q4_engine *e = new q4_engine; e->m = *m; e->pin = pin > 0; e->nmax = std::max(8, (max_batch + 7) / 8 * 8);
    if (hipStreamCreate(&e->q) != hipSuccess) return fail(e, "cannot create a stream");
    if (pin > 0) {
        void *d = nullptr; e->huge = huge_pages(m->map, m->map_len);
        if (hipHostRegister((void *)m->map, m->map_len, hipExtHostRegisterCoarseGrained) != hipSuccess) return fail(e, "cannot map the model file for the GPU");
        e->registered = true; if (hipHostGetDevicePointer(&d, (void *)m->map, 0) != hipSuccess) return fail(e, "no device address for the model file");
        e->dev = (const uint8_t *)d;
    } else { e->keep = pin < 0; for (size_t c = (size_t)m->n_layer * (NX + 1); e->have.empty();) { e->have.assign(c, 0); e->used.assign(c, 0); e->host.assign(c, nullptr); } e->stage_cap = (size_t)512 << 20; if (!e->keep && !e->halloc(e->stage, e->stage_cap)) return fail(e, "out of memory"); }
    const size_t N = e->nmax, W = chunk_words(1), V = m->n_vocab;
    bool ok = e->halloc(e->sg256, 16) && e->halloc(e->sg512, 32) && e->halloc(e->sg2048, 128) && e->halloc(e->sg4096, 256) && e->halloc(e->grid, 256) && e->halloc(e->ex, (size_t)(m->n_layer) * (NX + 1)) && e->halloc(e->tok, N) && e->halloc(e->rot, N * RD2 * 2) && e->halloc(e->emb, N * E)
        && e->halloc(e->logits, PEND * (V + 128)) && e->dalloc(e->x, N * HD) && e->dalloc(e->y, N * HD) && e->dalloc(e->lo, N * (LR + HC)) && e->dalloc(e->gate, N * HD) && e->dalloc(e->mixed, N * E) && e->dalloc(e->inject, N * HC) && e->dalloc(e->res, N * E)
        && e->dalloc(e->jres, N * NJ * E) && e->dalloc(e->jin, N * NJ * 2 * FF) && e->dalloc(e->jw, N * NJ) && e->dalloc(e->raw, N * CC) && e->dalloc(e->rows, (N + HSPARE) * RS) && e->dalloc(e->z, N * DI) && e->dalloc(e->o, std::max<size_t>(N, 2 * PEND) * DI)
        && e->dalloc(e->ba, N * 64) && e->dalloc(e->kq, N * 2 * HKV * D) && e->halloc(e->ids, N * NJ) && e->dalloc(e->A, (N + 8) * (HD / 32) * W) && e->dalloc(e->B, (N + 8) * NJ * (FF / 32) * W) && e->dalloc(e->qs, (size_t)HKV * (N + 2) * (D / 2) * 16);
    if (!ok) return fail(e, "out of memory");
    auto bits = [](uint16_t *o, const int8_t *s, int n) { for (int i = 0; i < n; i += 16) { unsigned b = 0; for (int j = 0; j < 16; j++) b |= (unsigned)(s[i + j] < 0) << j; o[i / 16] = (uint16_t)b; } };
    bits(e->sg256, m->sign256, 256); bits(e->sg512, m->sign512, 512); bits(e->sg2048, m->sign2048, 2048); bits(e->sg4096, m->sign4096, 4096);
    for (int k = 0; k < 256; k++) e->grid[k] = t3_grid(k);
    if (pin > 0) for (int l = 0; l < m->n_layer; l++) for (int x = 0; x <= NX; x++) { const q4_layer &L = m->layer[l]; const q4_mat *w[3] = { &L.gate[x], &L.up[x], &L.down[x] }; for (int i = 0; i < 3; i++) { e->ex[l * (NX + 1) + x].w[i] = e->at(*w[i]); e->ex[l * (NX + 1) + x].type[i] = w[i]->type; } }
    return e;
}
double q4_preload(q4_engine *e) { return e->keep ? e->preload() : 1; }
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
    int cap = std::max(s->cap, 1024); while (cap < need) cap *= 2;
    cap = std::min(cap, s->ctx); const size_t row = (size_t)HKV * D * sizeof(half);
    for (int l = 0; l < s->e->m.n_layer; l++) if (s->e->m.layer[l].attn) for (half **p : { &s->k[l], &s->v[l] }) {
        half *n = nullptr; if (hipMalloc(&n, cap * row) != hipSuccess) return false;
        if (*p) { if (s->pos && hipMemcpy(n, *p, s->pos * row, hipMemcpyDeviceToDevice) != hipSuccess) return false; (void)hipFree(*p); }
        *p = n;
    }
    s->cap = cap; return true;
}
void q4_state_reset(q4_state *s) {
    s->pos = 0; s->h = KC - 1; s->pend = 0; s->ph = PH; s->toks.clear(); (void)hipMemsetAsync(s->ple, 0, (size_t)PH * HD * 4, s->e->q);
    for (int l = 0; l < s->e->m.n_layer; l++) if (s->M[l]) { (void)hipMemsetAsync(s->M[l], 0, (size_t)HV * S * S * 4, s->e->q); (void)hipMemsetAsync(s->raw[l], 0, (size_t)(KC - 1) * CC * 4, s->e->q); }
    s->e->wait();
}
q4_state *q4_state_new(q4_engine *e, int ctx) {
    q4_state *s = new q4_state; s->e = e; s->ctx = ctx; bool ok = hipMalloc(&s->ple, (size_t)(PH + HROWS + e->nmax) * HD * 4) == hipSuccess;
    for (int l = 0; l < e->m.n_layer && ok; l++) if (!e->m.layer[l].attn)
        ok = hipMalloc(&s->M[l], (size_t)HV * S * S * 4) == hipSuccess && hipMalloc(&s->raw[l], (size_t)HROWS * CC * 4) == hipSuccess && hipMalloc(&s->rows[l], (size_t)(HROWS + HSPARE) * RS * 4) == hipSuccess;
    if (!ok || !grow_kv(s, std::min(ctx, 1024))) { q4_state_free(s); return nullptr; }
    q4_state_reset(s); return s;
}
void q4_state_free(q4_state *s) {
    if (!s) return;
    if (s->ple) (void)hipFree(s->ple);
    for (int l = 0; l < Q4_MAX_LAYERS; l++) for (void *p : { (void *)s->M[l], (void *)s->raw[l], (void *)s->rows[l], (void *)s->k[l], (void *)s->v[l] }) if (p) (void)hipFree(p);
    delete s;
}
int q4_state_pos(const q4_state *s) { return s->pos; }

/* rows of the n-gram table for tokens [p, p + n) of s->toks, unpacked (IQ4_NL: FP16 scale, 32 x 4 bits that index 16 values) */
static bool ngram_rows(const q4_engine *e, const q4_state *s, int p, int n, float *out) {
    static const int8_t val[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 }; const q4_model &m = e->m; bool ok = true;
    for (int t = 0; t < n; t++) {
        uint64_t c[3] = { (uint64_t)s->toks[p + t], (uint64_t)m.eos, (uint64_t)m.eos };
        for (int j = 1; j < 3 && p + t - j >= 0 && s->toks[p + t - j] != m.eos; j++) c[j] = (uint64_t)s->toks[p + t - j];
        const uint64_t two = c[0] * m.ple_mult[0] ^ c[1] * m.ple_mult[1], three = two ^ c[2] * m.ple_mult[2];
        for (int h = 0; h < 16; h++) {
            const int64_t row = (int64_t)((h < 8 ? two : three) % (uint64_t)m.ple_vocab[h]) + m.ple_offset[h]; uint8_t b[72]; ok = pread(m.table_fd, b, 72, (off_t)(m.table_off + (uint64_t)row * 72)) == 72 && ok;
            for (int g = 0; g < 4; g++) { half d; memcpy(&d, b + g * 18, 2); float *o = out + ((size_t)t * 16 + h) * 128 + g * 32; for (int j = 0; j < 16; j++) { o[j] = (float)d * val[b[g * 18 + 2 + j] & 15]; o[16 + j] = (float)d * val[b[g * 18 + 2 + j] >> 4]; } }
        }
    }
    return ok;
}

struct Pending { int mode = 0; const float *res = nullptr; };      /* block output that still has to be added to the streams */
/* mixer: adds the pending output, leaves the mixed row in mixed (if asked) and as matrix input in A; last = the one before the output matrix */
template <int HAD> static void mixer(q4_engine *e, const q4_mixer &X, int n, Pending &p, int T, bool last, bool keep) {
    const float *norm = e->at(X.norm, HD * 4); const uint8_t *down = e->at(X.down_inject), *up = e->at(X.up); const int T0 = tile_size(n), ld = LR + (last ? 0 : HC);
    if (p.mode == 0) RUN(e, k_mix_in<0>, HC, n, 128, e->x, nullptr, nullptr, nullptr, norm, e->m.eps, e->y, e->A, T0);
    else if (p.mode == 1) RUN(e, k_mix_in<1>, HC, n, 128, e->x, p.res, e->inject, nullptr, norm, e->m.eps, e->y, e->A, T0);
    else RUN(e, k_mix_in<2>, HC, n, 128, e->x, p.res, e->inject, e->jw, norm, e->m.eps, e->y, e->A, T0);
    product(e, "mixer down", X.down_inject.type, HD, n, e->A, { { down, ld, e->lo, ld } });
    RUN(e, k_mix_mid, (n + 3) / 4, 1, 64, e->lo, ld, n, e->sg256, e->inject, e->B, T0);
    product(e, "mixer up", X.up.type, LR, n, e->B, { { up, HD, e->gate, HD } });
    RUN(e, k_mix_out<HAD>, n, 1, 128, e->y, e->gate, keep || e->trace ? e->mixed : nullptr, e->sg2048, e->A, T);
}
static void rope(const q4_engine *e, float *r, int pos, int n) {
    for (int t = 0; t < n; t++) for (int j = 0; j < RD2; j++) { const double a = (pos + t) * pow(e->m.rope_base, -2.0 * j / (2 * RD2)); r[(t * RD2 + j) * 2] = (float)cos(a); r[(t * RD2 + j) * 2 + 1] = (float)sin(a); }
}
/* one pass over at most nmax tokens; leaves the streams in x, and the last experts' output still to be added */
static Pending pass(q4_engine *e, q4_state *s, int n) {
    const q4_model &m = e->m; const int T = tile_size(n); const bool small = n <= PEND;
    const int h0 = s->h, pend = s->pend; const bool compact = small && h0 + 8 > HROWS, settle = pend && (!small || pend + n > PEND); const int h = compact ? KC - 1 + pend : h0; Pending p;
    if (s->ph + n > PH + HROWS + e->nmax) { (void)hipMemcpyAsync(s->ple, s->ple + (size_t)(s->ph - PH) * HD, (size_t)PH * HD * 4, hipMemcpyDeviceToDevice, e->q); s->ph = PH; }
    if (e->pin || e->keep) RUN(e, k_embed4, n, 1, 128, e->tok, e->at(m.embd), e->x);
    else {                                       /* only the rows in use */
        const size_t rb = row_bytes(Q4_U27_1, E); std::vector<uint8_t> r(n * rb); for (int i = 0; i < n; i++) { memcpy(&r[i * rb], (const uint8_t *)m.embd.w + e->tok[i] * rb, rb); e->tok[i] = i; }
        RUN(e, k_embed4, n, 1, 128, e->tok, e->at(r.data(), r.size()), e->x);
    }
    e->see("hc_init", -1, e->x, n, HD, HD);
    for (int l = 0; l < m.n_layer; l++) {
        const q4_layer &L = m.layer[l];
        if (l == m.ple_layer || (e->force && l)) {
            if (p.mode) { RUN(e, k_mix_in<2>, HC, n, 128, e->x, p.res, e->inject, e->jw, e->at(L.mix[0].norm, HD * 4), m.eps, e->y, e->A, T); p.mode = 0; e->see("l_last", l - 1, e->x, n, HD, HD); }      /* only for the sum */
            if (e->force) { e->wait(); e->force(e->trace_arg, l, e->x, n); }
        }
        if (l == m.ple_layer) {
            float *hist = s->ple + (size_t)s->ph * HD;
            RUN(e, k_ple_in, n, 1, 128, e->emb, e->A, T);
            product(e, "ngram key, value", m.ple_key.type, E, n, e->A, { { e->at(m.ple_key), HD, e->gate, HD }, { e->at(m.ple_value), E, e->mixed, E } });
            RUN(e, k_ple_gate, HC, n, 128, e->x, e->gate, e->mixed, e->at(m.ple_norm_key, HD * 4), e->at(m.ple_norm_query, HD * 4), e->at(m.ple_norm_conv, HD * 4), m.eps, hist);
            RUN(e, k_ple_conv, HD / 64, n, 64, e->x, hist, e->at(m.ple_conv, HD * 8));
        }
        mixer<1024>(e, L.mix[0], n, p, T, false, false);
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
        } else {
            product(e, "attention in", L.q.type, E, n, e->A, { { e->at(L.q), 2 * H * D, e->raw, 2 * H * D }, { e->at(L.k), HKV * D, e->kq, HKV * D }, { e->at(L.v), HKV * D, e->z, HKV * D } });
            const int at = (n + 1) / 2;
            RUN(e, k_qk, H + 2 * HKV, n, 64, e->raw, e->kq, e->z, e->at(L.qnorm, D * 4), e->at(L.knorm, D * 4), m.eps, e->rot, s->k[l], s->v[l], e->qs, s->pos, 2, at, 0);
            RUN(e, k_attn<2>, HKV, at, 256, e->qs, s->k[l], s->v[l], e->o, s->pos, n, at);
            e->see("attn_pregate", l, e->o, n, H * D, H * D);
            RUN(e, k_attn_out4, H * D / 1024, n, 64, e->o, e->raw, e->sg4096, e->B, T);
            product(e, "attention out", L.o.type, H * D, n, e->B, { { e->at(L.o), E, e->res, E } });
            e->see("attn_output", l, e->res, n, E, E);
        }
        p = { 1, e->res };
        mixer<512>(e, L.mix[1], n, p, 1, false, true);
        e->see("hc_mixed*2", l, e->mixed, n, E, E);
        if (L.router_f16) RUN(e, k_router<half>, n, 1, 1024, e->mixed, e->at((const half *)L.router, NX * E * 2), e->at(L.shared_gate, E * 4), e->ids, e->jw);
        else RUN(e, k_router<float>, n, 1, 1024, e->mixed, e->at((const float *)L.router, NX * E * 4), e->at(L.shared_gate, E * 4), e->ids, e->jw);
        Expert *ex = e->ex + l * (NX + 1);
        if (e->keep && !e->frozen) { e->wait(); e->experts(l, e->ids, n * NJ); }
        if (!e->pin && !e->keep) {               /* copy the experts that were chosen */
            e->wait(); std::vector<bool> have(NX + 1);
            for (int j = 0; j < n * NJ; j++) if (const int i = e->ids[j]; !have[i]) { have[i] = true; const q4_mat *w[3] = { &L.gate[i], &L.up[i], &L.down[i] }; for (int k = 0; k < 3; k++) { ex[i].w[k] = e->at(*w[k]); ex[i].type[k] = w[k]->type; } }
        }
        RUN(e, k_expert_in, n * NJ, 2 * FF / 64, 256, ex, e->ids, e->A, e->jin, e->grid);
        RUN(e, k_expert_act, (n * NJ + 1) / 2, 1, 64, e->jin, e->sg512, e->B, n * NJ);
        RUN(e, k_expert_out, n * NJ, E / 64, 64, ex, e->ids, e->B, e->jres, e->grid);
        p = { 2, e->jres }; e->release();
    }
    if (small) { s->h = h + n; s->pend = settle ? n : pend + n; } else { s->h = KC - 1; s->pend = 0; }
    s->ph += n; return p;
}
int q4_forward(q4_engine *e, q4_state *s, const int32_t *tok, int n, float *logits, int n_logits) {
    if (n < 1 || !grow_kv(s, s->pos + n)) return -1;
    const q4_model &m = e->m; n_logits = std::min(n_logits, n); const int hi = m.head_hi.out, lo = m.head_lo.out, V = m.n_vocab;
    if (e->prof) { e->wait(); e->t_last = now(); }
    for (int i = 0; i < n;) {
        const int c = std::min(n - i, e->nmax), nl = std::max(0, i + c - (n - n_logits));
        memcpy(e->tok, tok + i, c * sizeof *tok); s->toks.insert(s->toks.end(), tok + i, tok + i + c); rope(e, e->rot, s->pos, c); { const double t = now(); if (!ngram_rows(e, s, s->pos, c, e->emb)) return -1; e->t_fwd += now() - t; }
        Pending p = pass(e, s, c); s->pos += c;
        if (nl) {                                /* the mixer runs for all tokens of the pass, the output matrix for the last ones */
            mixer<0>(e, m.head_mix, c, p, 1, true, true); e->see("l_last", m.n_layer - 1, e->x, c, HD, HD); e->see("result_norm", -1, e->mixed, c, E, E);
            for (int t = c - nl; t < c; t += PEND) {
                const int k = std::min(PEND, c - t), T = tile_size(k); float *yh = e->logits, *yl = e->logits + (size_t)PEND * hi;
                RUN(e, k_ple_in, k, 1, 128, e->mixed + (size_t)t * E, e->A, T);
                product(e, "head, 81 levels", m.head_hi.type, E, k, e->A, { { e->at(m.head_hi), hi, yh, hi } }); product(e, "head, 27 levels", m.head_lo.type, E, k, e->A, { { e->at(m.head_lo), lo, yl, lo } });
                if (!e->wait()) return -1;
                const double t0 = now();
                for (int j = 0; j < k && logits; j++) { float *o = logits + (size_t)(i + t + j - (n - n_logits)) * V; for (int v = 0; v < V; v++) { const int r = m.head_row[v]; o[v] = r < hi ? yh[(size_t)j * hi + r] : yl[(size_t)j * lo + r - hi]; } }
                e->t_fwd += now() - t0;
                e->release();
            }
        }
        if (!e->wait()) return -1;
        e->release(); i += c;
    }
    return 0;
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
    m.n_layer = (int)(n("block_count") - n("nextn_predict_layers")); m.rope_base = (float)n("rope.freq_base"); m.eps = (float)n("attention.layer_norm_rms_epsilon"); m.map = g.map; m.map_len = g.len;
    m.embd = mat(g, "token_embd.weight"); m.head_hi = mat(g, "output_hi.weight"); m.head_lo = mat(g, "output_lo.weight"); m.head_row = (const int32_t *)g.get("output_inv_perm").data; m.n_vocab = m.embd.out; m.head_mix = mix(g, "output_hc_", "down.weight");
    m.ple_layer = (int)arr("ple.layers")[0]; const std::string pb = "blk." + std::to_string(m.ple_layer) + ".ple_"; m.eos = (int)n("ple.eos_token_id"); m.ple_key = mat(g, pb + "key.weight"); m.ple_value = mat(g, pb + "value.weight");
    m.ple_norm_key = g.f(pb + "norm_key.weight"); m.ple_norm_query = g.f(pb + "norm_query.weight"); m.ple_norm_conv = g.f(pb + "norm_conv.weight"); m.ple_conv = (const uint16_t *)g.get(pb + "conv1d.weight").data;
    for (int i = 0; i < 3; i++) m.ple_mult[i] = (uint64_t)arr("ple.layer_multipliers")[i];
    for (int i = 0; i < 16; i++) { m.ple_vocab[i] = arr("ple.head_vocab_sizes")[i]; m.ple_offset[i] = arr("ple.head_offsets")[i]; }
    const Gguf::T &t = table.get("per_layer_token_embd.weight"); if (t.type != 20 || t.dim[0] != 128) { fprintf(stderr, "n-gram table: expected IQ4_NL rows of 128\n"); exit(1); }
    m.table_fd = ::open(table_file, O_RDONLY); m.table_off = (uint64_t)((const uint8_t *)t.data - table.map);
    g_sign.assign(g.signs.begin(), g.signs.end()); size_t o = 0; for (int64_t w : g.widths) { (w == 256 ? m.sign256 : w == 512 ? m.sign512 : w == 2048 ? m.sign2048 : m.sign4096) = &g_sign[o]; o += w; }
    for (int l = 0; l < m.n_layer; l++) {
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
    if (hipHostMalloc(&w, (size_t)2048 * row_bytes(Q4_Q8_0, KM), 0) != hipSuccess || hipHostMalloc(&x, NM * KM * 4, 0) != hipSuccess || hipHostMalloc(&y, (size_t)NM * NJ * E * 4, 0) != hipSuccess || hipHostMalloc(&ids, 64 * 4, 0) != hipSuccess || hipHostMalloc(&ex, sizeof(Expert) * 4, 0) != hipSuccess) return false;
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
            float *xk = y + (size_t)NM * 1024; for (int t = 0; t < NM; t++) memcpy(xk + (size_t)t * K, x + (size_t)t * KM, K * 4);
            const int T = tile_size(n); k_test_put<<<dim3(K / 256, NM), dim3(64), 0, e->q>>>(xk, e->A, K, T); memset(y, 0xff, (size_t)NM * 1024 * 4); product(e, "", type, K, n, e->A, { { w, R0, y, R0 }, { w + (size_t)R0 * rb, R1, y + NM * R0, R1 } }); e->wait();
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
    for (void *p : { (void *)w, (void *)x, (void *)y, (void *)ids, (void *)ex }) (void)hipHostFree(p);
    return ok;
}
int main(int argc, char **argv) {
    const char *model = nullptr, *table = nullptr, *trace = nullptr, *tokens = nullptr, *out = nullptr; int batch = 128, ctx = 4096, chunk = 0, pin = 1; bool test = false, force = false, bench = false, live = false, pre = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i]; auto next = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
        if (a == "--trace") trace = next(); else if (a == "--tokens") tokens = next(); else if (a == "--logits") out = next(); else if (a == "--batch") batch = atoi(next()); else if (a == "--chunk") chunk = atoi(next()); else if (a == "--ctx") ctx = atoi(next()); else if (a == "--test") test = true; else if (a == "--copy") pin = 0; else if (a == "--force") force = true; else if (a == "--keep") pin = -1; else if (a == "--bench") bench = true; else if (a == "--live") live = true; else if (a == "--preload") pre = true; else if (!model) model = argv[i]; else table = argv[i];
    }
    if (!model || !table) { printf("usage: %s MODEL.gguf TABLE.gguf [--test] [--copy] [--batch N] [--ctx N] [--tokens FILE [--trace DIR] [--logits FILE] [--chunk N]]\n", argv[0]); return 1; }
    setvbuf(stdout, nullptr, _IOLBF, 0); Gguf g, t; if (!g.open(model) || !t.open(table)) return 1;
    const q4_model m = load(g, t, table); const long av0 = meminfo("MemAvailable"); const double t0 = now(); char err[256] = "";
    q4_engine *e = q4_open(&m, batch, pin, err, sizeof err); if (!e) { fprintf(stderr, "%s\n", err); return 1; }
    q4_state *s = q4_state_new(e, ctx); if (!s) { fprintf(stderr, "out of memory\n"); return 1; }
    printf("opened in %.2f s, %.1f%% of the file in 2 MB pages; available memory %ld -> %ld MiB\n", now() - t0, e->huge * 100, av0, meminfo("MemAvailable"));
    if (pre) { const double a = now(), f = q4_preload(e); printf("loaded %.1f%% of the experts in %.1f s; available memory %ld MiB\n", f * 100, now() - a, meminfo("MemAvailable")); }
    if (test && !selftest(e)) { printf("self-test FAILED\n"); return 1; }
    if (tokens && !bench) {
        std::vector<int32_t> v = read_tokens(tokens); const int n = (int)v.size(), c = chunk ? chunk : n; std::vector<float> lg((size_t)n * m.n_vocab); Trace tr{ trace ? trace : "", 0 }; if (trace) { e->trace = on_trace; e->trace_arg = &tr; if (force) e->force = on_force; }
        for (int i = 0; i < n; i += c) { tr.from = i; if (q4_forward(e, s, &v[i], std::min(c, n - i), &lg[(size_t)i * m.n_vocab], std::min(c, n - i))) { fprintf(stderr, "forward failed\n"); return 1; } }
        if (out) { FILE *f = fopen(out, "wb"); fwrite(lg.data(), 4, lg.size(), f); fclose(f); printf("logits of %d tokens -> %s\n", n, out); }
    }
    if (bench) {                                 /* the same tokens every time; in copy mode the first round collects their weights */
        const std::vector<int32_t> v = tokens ? read_tokens(tokens) : std::vector<int32_t>{ 760, 23117, 308, 552, 5000, 314, 264, 4471, 628, 381, 23424, 303, 1925, 440, 307, 1433 }; std::vector<float> lg((size_t)PEND * m.n_vocab);
        const int total = 8; for (int k : { 1, 2, 4, 8 }) {
            std::vector<double> ms; double fwd = 0;
            for (int r = 0; r < 14; r++) { q4_state_reset(s); e->frozen = e->keep && r > 0 && !live; e->t_fwd = 0; const double a = now(); for (int i = 0; i < total; i += k) if (q4_forward(e, s, &v[i], k, lg.data(), k)) return 1; if (r > 3) { ms.push_back((now() - a) * 1e3 / (total / k)); fwd += e->t_fwd; } }
            std::sort(ms.begin(), ms.end()); printf("batches of %d: %.2f ms per pass (fastest %.2f; host work in it %.2f) = %.1f tok/s\n", k, ms[ms.size() / 2], ms[0], fwd * 1e3 / ms.size() / (total / k), k * 1e3 / ms[ms.size() / 2]);
            if (k == 2 || k == 8) continue;
            q4_state_reset(s); e->prof = true; e->ps.clear(); const double a = now(); q4_forward(e, s, v.data(), k, lg.data(), k); const double b = now(); e->prof = false; std::sort(e->ps.begin(), e->ps.end(), [](auto &x, auto &y) { return x.t > y.t; });
            printf("  one kernel at a time, %d tokens: %.1f ms\n", k, (b - a) * 1e3); for (auto &p : e->ps) printf("    %-18s %5ld x %8.1f us = %7.2f ms\n", p.k, p.n, p.t / p.n * 1e6, p.t * 1e3);
        }
        size_t b = 0; for (auto *v : { &e->fixed, &e->moving }) for (auto &a : *v) b += a.at; printf("weights in use: %.2f GB, %ld experts\n", b / 1e9, e->loaded);
    }
    q4_state_free(s); q4_close(e); return 0;
}
#endif
