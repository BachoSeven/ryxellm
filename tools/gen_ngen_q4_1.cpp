// Build-time generator for xellm's fused Q4_1/Q4_K -> FP16 DPAS native ELF (HW::XeHPG / ARL-H).
// Emits a single standalone Level Zero native ELF (no libdnnl/ngen needed at runtime).
//
// Kernel signature:
//   ngen_gemm_q4_1(const half *A, const uint32_t *WQS, const uint16_t *WD, float *C,
//                  int32_t M, int32_t N, int32_t K, int32_t ld_a, int32_t ld_c)
// Constraints (enforced by caller in src/gpu/gpu_dispatch.c):
//   M >= 64, (M % 64) == 0, (N % 128) == 0, (K % 32) == 0
//   Group size: (64, 1, 1)  Grid: (M / 64, N / 128, 1)
//
// ARL-H (Xe-LPG+) hardware rules enforced throughout:
//   - Zero :uq/:q (native int64) ALU instructions; all 64-bit address math uses :ud + acc0 carry.
//   - All multiplies use mul(:ud, :uw) (32x16-bit); mul(:ud, :ud) hangs ARL-H.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include "ngen.hpp"
#include "ngen_level_zero.hpp"

using namespace ngen;

struct GemmQ41Ngen : public LevelZeroCodeGenerator<HW::XeHPG> {
    void u64_add_u32_s(GRF dst, Subregister base_arg, Subregister off_ud) {
        addc(1, dst.ud(0), off_ud, base_arg.ud(0));
        mov(1, r250.ud(0), acc0.ud(0));
        add(1, dst.ud(1), r250.ud(0), base_arg.ud(1));
    }
    void u64_add_u32_s(GRF dst, GRF base, Subregister off_ud) {
        addc(1, dst.ud(0), base.ud(0), off_ud);
        mov(1, r250.ud(0), acc0.ud(0));
        add(1, dst.ud(1), base.ud(1), r250.ud(0));
    }
    void u64_add_imm_s(GRF dst, uint32_t imm) {
        addc(1, dst.ud(0), dst.ud(0), imm);
        mov(1, r250.ud(0), acc0.ud(0));
        add(1, dst.ud(1), dst.ud(1), r250.ud(0));
    }
    void u64_add_imm_s(GRF dst, GRF src, uint32_t imm) {
        addc(1, dst.ud(0), src.ud(0), imm);
        mov(1, r250.ud(0), acc0.ud(0));
        add(1, dst.ud(1), src.ud(1), r250.ud(0));
    }

    // Unpack 4 packed uint32 GRFs (pk0..pk3) -> 8 f16 GRFs (dst+0..dst+7) for 16 K elements:
    //   shift = 0 for low nibbles (k=0..15), shift = 4 for high nibbles (k=16..31)
    //   Exact formula: w = (as_half(0x6400 | q) - 1024.0h) * d + m (zero overflow risk).
    void unpack_q4_half(GRF dst_base, GRF pk_base, GRF dm_reg, int shift, GRF t0, GRF t1, bool is_q4_0) {
        // Duplicate each lane's d (and m for Q4_1) into pairs [x0,x0,...,x7,x7] using trivial SIMD8 u32 ops.
        mov(8, r222.ud(), dm_reg.uw(0)(8, 8, 1));
        shl(8, t0.ud(), r222.ud(), 16);
        or_(8, r222.ud(), r222.ud(), t0.ud());
        if (!is_q4_0) {
            mov(8, r223.ud(), dm_reg.uw(8)(8, 8, 1));
            shl(8, t1.ud(), r223.ud(), 16);
            or_(8, r223.ud(), r223.ud(), t1.ud());
        }
        // Q4_0: w = (q - 8) * d = (as_half(0x6400 | q) - 1032.0h) * d  (0xE408 = -1032.0h)
        // Q4_1: w = q * d + m   = (as_half(0x6400 | q) - 1024.0h) * d + m  (0xE400 = -1024.0h)
        const uint16_t sub_bias_hf = is_q4_0 ? uint16_t(0xE408) : uint16_t(0xE400);

        for (int p = 0; p < 4; p++) {
            GRF pk = GRF(pk_base.getBase() + p);
            GRF d0 = GRF(dst_base.getBase() + p * 2 + 0);
            GRF d1 = GRF(dst_base.getBase() + p * 2 + 1);
            if (shift == 0) {
                and_(8, t0.ud(), pk.ud(), 0x0000000Fu);
                shl(8,  t1.ud(), pk.ud(), 8);
                and_(8, t1.ud(), t1.ud(), 0x000F0000u);
            } else {
                shr(8,  t0.ud(), pk.ud(), 4);
                and_(8, t0.ud(), t0.ud(), 0x0000000Fu);
                shl(8,  t1.ud(), pk.ud(), 4);
                and_(8, t1.ud(), t1.ud(), 0x000F0000u);
            }
            or_(8, d0.ud(), t0.ud(), t1.ud());
            or_(8, d0.ud(), d0.ud(), 0x64006400u);
            add(16, d0.hf(), d0.hf(), Immediate::hf(sub_bias_hf));
            if (is_q4_0) mul(16, d0.hf(), d0.hf(), r222.hf());
            else         mad(16, d0.hf(), r223.hf(), d0.hf(), r222.hf());

            if (shift == 0) {
                shr(8,  t0.ud(), pk.ud(), 16);
                and_(8, t0.ud(), t0.ud(), 0x0000000Fu);
                shr(8,  t1.ud(), pk.ud(), 8);
                and_(8, t1.ud(), t1.ud(), 0x000F0000u);
            } else {
                shr(8,  t0.ud(), pk.ud(), 20);
                and_(8, t0.ud(), t0.ud(), 0x0000000Fu);
                shr(8,  t1.ud(), pk.ud(), 12);
                and_(8, t1.ud(), t1.ud(), 0x000F0000u);
            }
            or_(8, d1.ud(), t0.ud(), t1.ud());
            or_(8, d1.ud(), d1.ud(), 0x64006400u);
            add(16, d1.hf(), d1.hf(), Immediate::hf(sub_bias_hf));
            if (is_q4_0) mul(16, d1.hf(), d1.hf(), r222.hf());
            else         mad(16, d1.hf(), r223.hf(), d1.hf(), r222.hf());
        }
    }

    GemmQ41Ngen(bool is_q4_0, int wg_m)
        : LevelZeroCodeGenerator<HW::XeHPG>(Product{ProductFamily::ARL, 0, PlatformType::Integrated}) {
        if (wg_m == 64)
            externalName(is_q4_0 ? "ngen_gemm_q4_0" : "ngen_gemm_q4_1");
        else
            externalName(is_q4_0 ? "ngen_gemm_q4_0_32" : "ngen_gemm_q4_1_32");
        newArgument("A",    ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        newArgument("WQS",  ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        newArgument("WD",   ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        newArgument("C",    ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        newArgument("M",    DataType::d);
        newArgument("N",    DataType::d);
        newArgument("K",    DataType::d);
        newArgument("ld_a", DataType::d);
        newArgument("ld_c", DataType::d);
        requireSIMD(8);
        requireGRF(256);
        requireDPAS();
        requireLocalID(1);
        requireLocalSize();
        finalizeInterface();
        setDefaultAutoSWSB(true);
        setDefaultNoMask(true);
        prologue();

        const int m_tiles = (wg_m == 64) ? 4 : 2;  // per subgroup: 32x32 (64x128 WG) or 16x32 (32x128 WG)

        auto argA   = getArgument("A");
        auto argWQS = getArgument("WQS");
        auto argWD  = getArgument("WD");
        auto argC   = getArgument("C");
        auto argK   = getArgument("K");
        auto argLdA = getArgument("ld_a");
        auto argLdC = getArgument("ld_c");

        // Flipped grid: gid_x = tok WG (M/wg_m), gid_y = col WG (N/128) -> tok WGs share B in L2.
        auto wg_m_idx = r11.d(0);
        auto wg_n_idx = r11.d(1);
        mov(1, wg_m_idx, r0.d(1));
        mov(1, wg_n_idx, r0.d(6));

        auto lid_x  = getLocalID(0);
        auto sg_id  = r12.d(0);
        auto m_half = r12.d(1);
        auto n_q    = r12.d(2);
        auto m_base = r12.d(3);
        auto n_base = r12.d(4);
        mov(1, sg_id, lid_x.uw(0));
        shr(1, sg_id, sg_id, 3);
        and_(1, m_half, sg_id, 4);
        shr(1, m_half, m_half, 2);
        and_(1, n_q, sg_id, 3);

        shl(1, m_base, wg_m_idx, (wg_m == 64) ? 6 : 5);
        shl(1, r12.d(5), m_half, (wg_m == 64) ? 5 : 4);
        add(1, m_base, m_base, r12.d(5));
        shl(1, n_base, wg_n_idx, 7);
        shl(1, r12.d(5), n_q, 5);
        add(1, n_base, n_base, r12.d(5));

        // Zero accumulators c[m_tiles][4] in r32..
        for (int g = 32; g < 32 + m_tiles * 4 * 8; g++) mov(8, GRF(g).f(), 0.0f);

        // strideA = ld_a * 2 bytes, strideA8 = ld_a * 16 bytes
        auto strideA  = r16.ud(0);
        auto strideA8 = r16.ud(1);
        auto nb       = r16.ud(2);
        auto wqs_gs   = r16.ud(3);
        auto wd_gs    = r16.ud(4);
        shl(1, strideA,  argLdA, 1);
        shl(1, strideA8, argLdA, 4);
        shr(1, nb, argK, 5);
        shl(1, wqs_gs, nb, 7);
        shl(1, wd_gs,  nb, is_q4_0 ? 4 : 5);

        mul(1, r18.ud(0), strideA, m_base.uw());
        u64_add_u32_s(r240, argA, r18.ud(0));
        for (int i = 1; i < m_tiles; i++)
            u64_add_u32_s(GRF(240 + i * 2), GRF(240 + (i - 1) * 2), strideA8);

        auto g0 = r19.ud(0);
        shr(1, g0, n_base, 3);
        mul(1, r20.ud(0), wqs_gs, g0.uw());
        u64_add_u32_s(r248, argWQS, r20.ud(0));
        mul(1, r20.ud(1), wd_gs,  g0.uw());
        u64_add_u32_s(r238, argWD,  r20.ud(1));

        auto k_rem = r22.d(0);
        auto tmp   = r250;
        mov(1, k_rem, nb);

        Label kloop;
        mark(kloop);

        // Load all 4 j-groups' packed Q4_1 nibbles (4 x 128B) + scales (4 x 32B)
        mov(2, r224.ud(0)(1), r248.ud(0)(1));
        u64_add_u32_s(r226, r224, wqs_gs);
        u64_add_u32_s(r228, r226, wqs_gs);
        u64_add_u32_s(r230, r228, wqs_gs);
        for (int j = 0; j < 4; j++)
            load(1, GRF(200 + j * 4), D32T(32) | L1C_L3C, A64, GRF(224 + j * 2));

        mov(2, r224.ud(0)(1), r238.ud(0)(1));
        u64_add_u32_s(r226, r224, wd_gs);
        u64_add_u32_s(r228, r226, wd_gs);
        u64_add_u32_s(r230, r228, wd_gs);
        for (int j = 0; j < 4; j++)
            load(1, GRF(216 + j), (is_q4_0 ? D32T(4) : D32T(8)) | L1C_L3C, A64, GRF(224 + j * 2));

        // Prefetch next k-block's WQS into L1/L2 while computing current block (skip on last block).
        Label no_pref;
        cmp(1 | gt | f0[0], k_rem, 1);
        jmpi(1 | ~f0[0], no_pref);
        u64_add_imm_s(r224, r248, 128);
        u64_add_u32_s(r226, r224, wqs_gs);
        u64_add_u32_s(r228, r226, wqs_gs);
        u64_add_u32_s(r230, r228, wqs_gs);
        for (int j = 0; j < 4; j++)
            load(1, null, D32T(32) | L1C_L3C, A64, GRF(224 + j * 2));
        mark(no_pref);

        for (int half = 0; half < 2; half++) {
            for (int i = 0; i < m_tiles; i++) {
                if (half == 0) mov(2, GRF(224 + i * 2).ud(0)(1), GRF(240 + i * 2).ud(0)(1));
                else           u64_add_imm_s(GRF(224 + i * 2), GRF(240 + i * 2), 32);
            }
            for (int r = 0; r < 8; r++) {
                for (int i = 0; i < m_tiles; i++)
                    load(1, GRF(160 + i * 8 + r), D32T(8) | L1C_L3C, A64, GRF(224 + i * 2));
                if (r < 7) {
                    for (int i = 0; i < m_tiles; i++) {
                        addc(1, GRF(224 + i * 2).ud(0), GRF(224 + i * 2).ud(0), strideA);
                        mov(1, tmp.ud(0), acc0.ud(0));
                        add(1, GRF(224 + i * 2).ud(1), GRF(224 + i * 2).ud(1), tmp.ud(0));
                    }
                }
            }
            for (int j = 0; j < 4; j++) {
                unpack_q4_half(r192, GRF(200 + j * 4), GRF(216 + j), half * 4, r220, r221, is_q4_0);
                for (int i = 0; i < m_tiles; i++) {
                    GRF c = GRF(32 + (i * 4 + j) * 8);
                    dpas(8, 8, 8, c.f(), c.f(), r192.hf(), GRF(160 + i * 8).hf());
                }
            }
        }

        for (int i = 0; i < m_tiles; i++) u64_add_imm_s(GRF(240 + i * 2), 64);
        u64_add_imm_s(r248, 128);
        u64_add_imm_s(r238, is_q4_0 ? 16 : 32);
        add(1, k_rem, k_rem, -1);
        cmp(1 | gt | f0[0], k_rem, 0);
        jmpi(1 | f0[0], kloop);

        // Coalesced C store via D32T(8) using ld_c (floats).
        auto strideC = r23.ud(0);
        shl(1, strideC, argLdC, 2);
        mul(1, r18.ud(0), strideC, m_base.uw());
        u64_add_u32_s(r240, argC, r18.ud(0));
        shl(1, r18.ud(1), n_base, 2);
        u64_add_u32_s(r240, r240, r18.ud(1));
        for (int i = 0; i < m_tiles; i++) {
            for (int j = 0; j < 4; j++) {
                u64_add_imm_s(r242, r240, (uint32_t)(j * 32));
                GRF c = GRF(32 + (i * 4 + j) * 8);
                for (int r = 0; r < 8; r++) {
                    store(1, D32T(8) | L1WB_L3WB, A64, r242, GRF(c.getBase() + r).f());
                    if (r < 7) u64_add_u32_s(r242, r242, strideC);
                }
            }
            if (i < m_tiles - 1) {
                shl(1, r18.ud(2), strideC, 3);
                u64_add_u32_s(r240, r240, r18.ud(2));
            }
        }
        epilogue();
    }
};

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s <q4_0|q4_1> [64|32] <out.elf>\n", argv[0]);
        return 1;
    }
    bool is_q4_0 = (argv[1][3] == '0');
    int wg_m = (argc == 4) ? atoi(argv[2]) : 64;
    if (wg_m != 64 && wg_m != 32) {
        fprintf(stderr, "wg_m must be 64 or 32\n");
        return 1;
    }
    const char *out_path = (argc == 4) ? argv[3] : argv[2];
    GemmQ41Ngen gen(is_q4_0, wg_m);
    auto bin = gen.getBinary();
    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        fprintf(stderr, "failed to open %s\n", out_path);
        return 1;
    }
    out.write(reinterpret_cast<const char *>(bin.data()), static_cast<std::streamsize>(bin.size()));
    return out.good() ? 0 : 1;
}
