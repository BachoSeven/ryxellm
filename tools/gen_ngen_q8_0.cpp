// Build-time generator for xellm's fused Q8_0 -> FP16 DPAS native ELF (HW::XeHPG / ARL-H).
// Emits standalone Level Zero native ELFs (no libdnnl/ngen needed at runtime).
//
// Kernel signature:
//   ngen_gemm_q8_0_{64,32}(const half *A, const uint32_t *WQS, const uint16_t *WD, float *C,
//                          int32_t M, int32_t N, int32_t K, int32_t ld_a, int32_t ld_c)
// Constraints (enforced by caller in src/gpu/gpu_dispatch.c):
//   M >= wg_m, (M % wg_m) == 0, (N % 128) == 0, (K % 32) == 0
//   wg_m=64: Group size (128, 1, 1), Grid (M / 64, N / 128, 1)  [4x4 SIMD8 subgroups, 16x32 each]
//   wg_m=32: Group size ( 64, 1, 1), Grid (M / 32, N / 128, 1)  [2x4 SIMD8 subgroups, 16x32 each]
//
// ARL-H (Xe-LPG+) hardware rules enforced throughout:
//   - Zero :uq/:q (native int64) ALU instructions; all 64-bit address math uses :ud + acc0 carry.
//   - All multiplies use mul(:ud, :uw) (32x16-bit); mul(:ud, :ud) hangs ARL-H.
//   - No mov(16, r.hf(), dm.hf(0)(1,2,0)); broadcast d via SIMD8 mov/shl/or_.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include "ngen.hpp"
#include "ngen_level_zero.hpp"

using namespace ngen;

struct GemmQ80Ngen : public LevelZeroCodeGenerator<HW::XeHPG> {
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

    // Unpack 4 packed uint32 GRFs (pk_base+0..pk_base+3, each lane = 4 signed int8 bytes)
    // -> 8 fp16 GRFs (dst_base+0..dst_base+7) for 16 K elements:
    //   w = as_half(0x6400 | (b ^ 0x80)) - 1152.0h   (0xE480 = -1152.0h)
    // Exact for all b in [-128, 127]. Scale wd is applied in FP32 after both dpas halves.
    // Mutates pk_base+0..3 in place via XOR 0x80808080u.
    void unpack_q8_half_unscaled(GRF dst_base, GRF pk_base, GRF t0, GRF t1) {
        const uint16_t sub_bias_hf = uint16_t(0xE480);  // -1152.0h = -(1024.0h + 128.0h)

        for (int p = 0; p < 4; p++) {
            GRF pk = GRF(pk_base.getBase() + p);
            GRF d0 = GRF(dst_base.getBase() + p * 2 + 0);
            GRF d1 = GRF(dst_base.getBase() + p * 2 + 1);
            xor_(8, pk.ud(), pk.ud(), 0x80808080u);

            // Bytes 0 and 1 -> d0.hf [b0, b1] per lane
            and_(8, t0.ud(), pk.ud(), 0x000000FFu);
            shl(8,  t1.ud(), pk.ud(), 8);
            and_(8, t1.ud(), t1.ud(), 0x00FF0000u);
            or_(8, d0.ud(), t0.ud(), t1.ud());
            or_(8, d0.ud(), d0.ud(), 0x64006400u);
            add(16, d0.hf(), d0.hf(), Immediate::hf(sub_bias_hf));

            // Bytes 2 and 3 -> d1.hf [b2, b3] per lane
            shr(8,  t0.ud(), pk.ud(), 16);
            and_(8, t0.ud(), t0.ud(), 0x000000FFu);
            shr(8,  t1.ud(), pk.ud(), 8);
            and_(8, t1.ud(), t1.ud(), 0x00FF0000u);
            or_(8, d1.ud(), t0.ud(), t1.ud());
            or_(8, d1.ud(), d1.ud(), 0x64006400u);
            add(16, d1.hf(), d1.hf(), Immediate::hf(sub_bias_hf));
        }
    }

    explicit GemmQ80Ngen(int wg_m)
        : LevelZeroCodeGenerator<HW::XeHPG>(Product{ProductFamily::ARL, 0, PlatformType::Integrated}) {
        externalName(wg_m == 64 ? "ngen_gemm_q8_0_64" : "ngen_gemm_q8_0_32");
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

        // Subgroup tile: 2x4 DPAS tiles (16 tokens x 32 output cols) per SIMD8 subgroup.
        //   wg_m=64: 16 subgroups (4 along M x 4 along N), local_size=128
        //   wg_m=32:  8 subgroups (2 along M x 4 along N), local_size=64
        auto lid_x  = getLocalID(0);
        auto sg_id  = r12.d(0);
        auto m_grp  = r12.d(1);
        auto n_q    = r12.d(2);
        auto m_base = r12.d(3);
        auto n_base = r12.d(4);
        mov(1, sg_id, lid_x.uw(0));
        shr(1, sg_id, sg_id, 3);
        shr(1, m_grp, sg_id, 2);
        and_(1, n_q, sg_id, 3);

        shl(1, m_base, wg_m_idx, wg_m == 64 ? 6 : 5);
        shl(1, r12.d(5), m_grp, 4);
        add(1, m_base, m_base, r12.d(5));
        shl(1, n_base, wg_n_idx, 7);
        shl(1, r12.d(5), n_q, 5);
        add(1, n_base, n_base, r12.d(5));

        // Zero 8 FP32 accumulators c[2][4] in r32..r95.
        for (int g = 32; g < 96; g++) mov(8, GRF(g).f(), 0.0f);

        // strideA = ld_a * 2 bytes, strideA8 = ld_a * 16 bytes
        auto strideA  = r16.ud(0);
        auto strideA8 = r16.ud(1);
        auto nb       = r16.ud(2);
        auto wqs_gs   = r16.ud(3);
        auto wd_gs    = r16.ud(4);
        shl(1, strideA,  argLdA, 1);
        shl(1, strideA8, argLdA, 4);
        shr(1, nb, argK, 5);
        shl(1, wqs_gs, nb, 8);   // nb * 256 bytes per 8-row group
        shl(1, wd_gs,  nb, 4);   // nb * 16 bytes per 8-row group

        // a_ptr[0] = r240, a_ptr[1] = r242
        mul(1, r18.ud(0), strideA, m_base.uw());
        u64_add_u32_s(r240, argA, r18.ud(0));
        u64_add_u32_s(r242, r240, strideA8);

        // wqs_ptr = r236, wd_ptr = r238
        auto g0 = r19.ud(0);
        shr(1, g0, n_base, 3);
        mul(1, r20.ud(0), wqs_gs, g0.uw());
        u64_add_u32_s(r236, argWQS, r20.ud(0));
        mul(1, r20.ud(1), wd_gs,  g0.uw());
        u64_add_u32_s(r238, argWD,  r20.ud(1));

        auto k_rem = r22.d(0);
        auto tmp   = r250;
        mov(1, k_rem, nb);

        Label kloop;
        mark(kloop);

        // Load all 4 j-groups' packed Q8_0 weights (4 x 256B = 32 GRFs: r192..r223).
        mov(2, r228.ud(0)(1), r236.ud(0)(1));
        u64_add_u32_s(r230, r228, wqs_gs);
        u64_add_u32_s(r232, r230, wqs_gs);
        u64_add_u32_s(r234, r232, wqs_gs);
        for (int j = 0; j < 4; j++)
            load(1, GRF(192 + j * 8), D32T(64) | L1C_L3C, A64, GRF(228 + j * 2));

        // Load all 4 j-groups' FP16 scales wd (4 x 16B = 4 GRFs: r224..r227).
        mov(2, r228.ud(0)(1), r238.ud(0)(1));
        u64_add_u32_s(r230, r228, wd_gs);
        u64_add_u32_s(r232, r230, wd_gs);
        u64_add_u32_s(r234, r232, wd_gs);
        for (int j = 0; j < 4; j++)
            load(1, GRF(224 + j), D32T(4) | L1C_L3C, A64, GRF(228 + j * 2));

        // Prefetch next k-block's WQS into L1/L2 while computing current block.
        Label no_pref;
        cmp(1 | gt | f0[0], k_rem, 1);
        jmpi(1 | ~f0[0], no_pref);
        u64_add_imm_s(r228, r236, 256);
        u64_add_u32_s(r230, r228, wqs_gs);
        u64_add_u32_s(r232, r230, wqs_gs);
        u64_add_u32_s(r234, r232, wqs_gs);
        for (int j = 0; j < 4; j++)
            load(1, null, D32T(64) | L1C_L3C, A64, GRF(228 + j * 2));
        mark(no_pref);

        // Load both FP16 activation halves: a_lo in r160..r175, a_hi in r144..r159.
        for (int half = 0; half < 2; half++) {
            const int a_base = (half == 0) ? 160 : 144;
            for (int i = 0; i < 2; i++) {
                if (half == 0) mov(2, GRF(228 + i * 2).ud(0)(1), GRF(240 + i * 2).ud(0)(1));
                else           u64_add_imm_s(GRF(228 + i * 2), GRF(240 + i * 2), 32);
            }
            for (int r = 0; r < 8; r++) {
                for (int i = 0; i < 2; i++)
                    load(1, GRF(a_base + i * 8 + r), D32T(8) | L1C_L3C, A64, GRF(228 + i * 2));
                if (r < 7) {
                    for (int i = 0; i < 2; i++) {
                        addc(1, GRF(228 + i * 2).ud(0), GRF(228 + i * 2).ud(0), strideA);
                        mov(1, tmp.ud(0), acc0.ud(0));
                        add(1, GRF(228 + i * 2).ud(1), GRF(228 + i * 2).ud(1), tmp.ud(0));
                    }
                }
            }
        }

        // Exact FP32 scale application matching gemm_q8_f16_xmx_slm64:
        //   b_lo in r176..r183, b_hi in r136..r143, d_tmp in r128..r135, ws_f32 in r186.
        for (int j = 0; j < 4; j++) {
            unpack_q8_half_unscaled(r176, GRF(192 + j * 8 + 0), r184, r185);
            unpack_q8_half_unscaled(r136, GRF(192 + j * 8 + 4), r184, r185);
            mov(8, r186.f(), GRF(224 + j).hf(0)(8, 8, 1));
            for (int i = 0; i < 2; i++) {
                for (int r = 0; r < 8; r++) mov(8, GRF(128 + r).f(), 0.0f);
                dpas(8, 8, 8, r128.f(), r128.f(), r176.hf(), GRF(160 + i * 8).hf());
                dpas(8, 8, 8, r128.f(), r128.f(), r136.hf(), GRF(144 + i * 8).hf());
                GRF c = GRF(32 + (i * 4 + j) * 8);
                for (int r = 0; r < 8; r++)
                    mad(8, GRF(c.getBase() + r).f(), GRF(c.getBase() + r).f(), GRF(128 + r).f(), r186.f());
            }
        }

        u64_add_imm_s(r240, 64);
        u64_add_imm_s(r242, 64);
        u64_add_imm_s(r236, 256);
        u64_add_imm_s(r238, 16);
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
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 4; j++) {
                u64_add_imm_s(r242, r240, (uint32_t)(j * 32));
                GRF c = GRF(32 + (i * 4 + j) * 8);
                for (int r = 0; r < 8; r++) {
                    store(1, D32T(8) | L1WB_L3WB, A64, r242, GRF(c.getBase() + r).f());
                    if (r < 7) u64_add_u32_s(r242, r242, strideC);
                }
            }
            if (i == 0) {
                shl(1, r18.ud(2), strideC, 3);
                u64_add_u32_s(r240, r240, r18.ud(2));
            }
        }
        epilogue();
    }
};

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <64|32> <out.elf>\n", argv[0]);
        return 1;
    }
    int wg_m = atoi(argv[1]);
    if (wg_m != 64 && wg_m != 32) {
        fprintf(stderr, "wg_m must be 64 or 32\n");
        return 1;
    }
    GemmQ80Ngen gen(wg_m);
    auto bin = gen.getBinary();
    std::ofstream out(argv[2], std::ios::binary);
    if (!out) {
        fprintf(stderr, "failed to open %s\n", argv[2]);
        return 1;
    }
    out.write(reinterpret_cast<const char *>(bin.data()), static_cast<std::streamsize>(bin.size()));
    return out.good() ? 0 : 1;
}
