// Build-time generator for xellm's PTQ1_0 x Q8_128 INT8 DPAS native ELF (HW::XeHPG / ARL-H).
// Emits standalone Level Zero native ELFs (no libdnnl/ngen needed at runtime).
//
// Kernel signature:
//   ngen_gemm_ptq1_0_{64,32}(const uint8_t *qa_bytes, const uint8_t *wqs, const uint16_t *wd,
//                            float *C, int32_t M, int32_t N, int32_t K,
//                            int32_t qstride_bytes, int32_t ld_c)
// Constraints (enforced by caller in src/gpu/gpu_dispatch.c):
//   M >= wg_m, (M % wg_m) == 0, (N % 128) == 0, (K % 128) == 0
//   wg_m=64: Group size (128, 1, 1), Grid (M / 64, N / 128, 1)  [4x4 SIMD8 subgroups, 16x32 each]
//   wg_m=32: Group size ( 64, 1, 1), Grid (M / 32, N / 128, 1)  [2x4 SIMD8 subgroups, 16x32 each]
//
// ARL-H (Xe-LPG+) hardware rules enforced throughout:
//   - Zero :uq/:q (native int64) ALU instructions; all 64-bit address math uses :ud + acc0 carry.
//   - All multiplies use mul(:ud, :uw) (32x16-bit); mul(:ud, :ud) hangs ARL-H.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "ngen.hpp"
#include "ngen_level_zero.hpp"

using namespace ngen;

struct GemmPtq10Ngen : public LevelZeroCodeGenerator<HW::XeHPG> {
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

    // Unpack 2 packed uint32 GRFs (pk0, pk1) of PTQ1_0 trits (u in {0,1,2}) -> 8 int8 GRFs (w = u - 1 in {-1,0,+1}).
    // Exact byte map matches UNPACK_PTQ1_0_I8 in src/gpu/cl/gemm_special.cl:
    //   d[0] = pk0 & 0x03030303, d[1] = pk1 & 0x03030303, ...
    //   (u + 0x7f7f7f7f) ^ 0x80808080 maps {0,1,2} -> {-1,0,+1} with zero inter-byte carry.
    void unpack_ptq1_0_i8(GRF dst_base, GRF pk0, GRF pk1) {
        for (int p = 0; p < 4; p++) {
            GRF d0 = GRF(dst_base.getBase() + p * 2 + 0);
            GRF d1 = GRF(dst_base.getBase() + p * 2 + 1);
            if (p == 0) {
                and_(8, d0.ud(), pk0.ud(), 0x03030303u);
                and_(8, d1.ud(), pk1.ud(), 0x03030303u);
            } else {
                shr(8, d0.ud(), pk0.ud(), p * 2);
                shr(8, d1.ud(), pk1.ud(), p * 2);
                and_(8, d0.ud(), d0.ud(), 0x03030303u);
                and_(8, d1.ud(), d1.ud(), 0x03030303u);
            }
            add(8, d0.ud(), d0.ud(), 0x7f7f7f7fu);
            add(8, d1.ud(), d1.ud(), 0x7f7f7f7fu);
            xor_(8, d0.ud(), d0.ud(), 0x80808080u);
            xor_(8, d1.ud(), d1.ud(), 0x80808080u);
        }
    }

    explicit GemmPtq10Ngen(int wg_m)
        : LevelZeroCodeGenerator<HW::XeHPG>(Product{ProductFamily::ARL, 0, PlatformType::Integrated}) {
        externalName(wg_m == 64 ? "ngen_gemm_ptq1_0_64" : "ngen_gemm_ptq1_0_32");
        newArgument("A",             ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        newArgument("WQS",           ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        newArgument("WD",            ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        newArgument("C",             ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        newArgument("M",             DataType::d);
        newArgument("N",             DataType::d);
        newArgument("K",             DataType::d);
        newArgument("qstride_bytes", DataType::d);
        newArgument("ld_c",          DataType::d);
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
        auto argQS  = getArgument("qstride_bytes");
        auto argLdC = getArgument("ld_c");

        // Flipped grid: gid_x = tok WG (M/wg_m), gid_y = col WG (N/128) -> tok WGs share B in L2.
        auto wg_m_idx = r11.d(0);
        auto wg_n_idx = r11.d(1);
        mov(1, wg_m_idx, r0.d(1));
        mov(1, wg_n_idx, r0.d(6));

        // Subgroup tile: 2x4 DPAS tiles (16 tokens x 32 output cols) per SIMD8 subgroup.
        //   wg_m=64: 16 subgroups (4 along M x 4 along N)
        //   wg_m=32:  8 subgroups (2 along M x 4 along N)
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

        auto strideA  = r16.ud(0);
        auto strideA8 = r16.ud(1);
        auto nb32     = r16.ud(2);
        auto nb128    = r16.ud(3);
        auto wqs_gs   = r16.ud(4);
        auto wd_gs    = r16.ud(5);
        mov(1, strideA, argQS);
        shl(1, strideA8, strideA, 3);
        shr(1, nb32, argK, 5);
        shr(1, nb128, argK, 7);
        shl(1, wqs_gs, nb32, 6);   // nb32 * 64 bytes per 8-row group
        shl(1, wd_gs,  nb128, 4);  // nb128 * 16 bytes per 8-row group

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
        mov(1, k_rem, nb128);

        Label kloop;
        mark(kloop);

        // 1. Load all 4 j-groups' packed PTQ1_0 weights for the entire b128 block (4 x 256B = 32 GRFs: r192..r223).
        mov(2, r228.ud(0)(1), r236.ud(0)(1));
        u64_add_u32_s(r230, r228, wqs_gs);
        u64_add_u32_s(r232, r230, wqs_gs);
        u64_add_u32_s(r234, r232, wqs_gs);
        for (int j = 0; j < 4; j++)
            load(1, GRF(192 + j * 8), D32T(64) | L1C_L3C, A64, GRF(228 + j * 2));

        // 2. Load all 4 j-groups' FP16 row scales wd (4 x 16B = 4 GRFs: r224..r227).
        mov(2, r228.ud(0)(1), r238.ud(0)(1));
        u64_add_u32_s(r230, r228, wd_gs);
        u64_add_u32_s(r232, r230, wd_gs);
        u64_add_u32_s(r234, r232, wd_gs);
        for (int j = 0; j < 4; j++)
            load(1, GRF(224 + j), D32T(4) | L1C_L3C, A64, GRF(228 + j * 2));

        // 2b. Prefetch next b128 block's packed weights into L1/L2 while computing current block.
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

        // 3. Zero 8 INT32 accumulators a_s32[2][4] in r96..r159.
        for (int g = 96; g < 160; g++) mov(8, GRF(g).d(), 0);

        // 4. Load activation FP32 scales da[2][8] into r176..r177 (byte offset 0 of block_q8_128).
        mov(2, r228.ud(0)(1), r240.ud(0)(1));
        mov(2, r230.ud(0)(1), r242.ud(0)(1));
        for (int r = 0; r < 8; r++) {
            load(1, r189, D32T(1) | L1C_L3C, A64, r228);
            mov(1, r176.f(r), r189.f(0));
            load(1, r189, D32T(1) | L1C_L3C, A64, r230);
            mov(1, r177.f(r), r189.f(0));
            if (r < 7) {
                u64_add_u32_s(r228, r228, strideA);
                u64_add_u32_s(r230, r230, strideA);
            }
        }

        // 5. Chain 4 consecutive s8 x s8 dpas.8x8 calls (4 x 32 = 128 K-elements) into INT32 accumulators.
        for (int s = 0; s < 4; s++) {
            const uint32_t a_off = (uint32_t)(4 + s * 32);
            u64_add_imm_s(r228, r240, a_off);
            u64_add_imm_s(r230, r242, a_off);
            for (int r = 0; r < 8; r++) {
                load(1, GRF(160 + r), D32T(8) | L1C_L3C, A64, r228);
                load(1, GRF(168 + r), D32T(8) | L1C_L3C, A64, r230);
                if (r < 7) {
                    u64_add_u32_s(r228, r228, strideA);
                    u64_add_u32_s(r230, r230, strideA);
                }
            }
            for (int j = 0; j < 4; j++) {
                unpack_ptq1_0_i8(r178, GRF(192 + j * 8 + s * 2), GRF(192 + j * 8 + s * 2 + 1));
                for (int i = 0; i < 2; i++) {
                    GRF a = GRF(96 + (i * 4 + j) * 8);
                    dpas(8, 8, 8, a.d(), a.d(), r178.b(), GRF(160 + i * 8).b());
                }
            }
        }

        // 6. Scale INT32 accumulators by (ws[lane] * da[i*8 + r]) and accumulate into FP32 c[2][4].
        for (int j = 0; j < 4; j++) {
            mov(8, r186.f(), GRF(224 + j).hf(0)(8, 8, 1));  // ws[0..7] fp16 -> fp32
            for (int i = 0; i < 2; i++) {
                GRF da_reg = GRF(176 + i);
                GRF a = GRF(96 + (i * 4 + j) * 8);
                GRF c = GRF(32 + (i * 4 + j) * 8);
                for (int r = 0; r < 8; r++) {
                    mul(8, r187.f(), r186.f(), da_reg.f(r));
                    mov(8, r188.f(), GRF(a.getBase() + r).d());
                    mad(8, GRF(c.getBase() + r).f(), GRF(c.getBase() + r).f(), r188.f(), r187.f());
                }
            }
        }

        // Advance pointers by 1 block_q8_128 (132B), 4 PTQ1_0 sub-blocks (256B), 1 wd block (16B).
        u64_add_imm_s(r240, 132);
        u64_add_imm_s(r242, 132);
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
    GemmPtq10Ngen gen(wg_m);
    auto bin = gen.getBinary();
    std::ofstream out(argv[2], std::ios::binary);
    if (!out) {
        fprintf(stderr, "failed to open %s\n", argv[2]);
        return 1;
    }
    out.write(reinterpret_cast<const char *>(bin.data()), static_cast<std::streamsize>(bin.size()));
    return out.good() ? 0 : 1;
}
