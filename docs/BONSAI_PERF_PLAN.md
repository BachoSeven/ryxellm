# Ternary Bonsai-2.5 27B (`PTQ1_0` + `NextN` MTP) Optimization Plan

Target hardware: **Intel Core Ultra 7 255H** (Arrow Lake-H, 6P+8E+2LPE, AVX2 + AVX-VNNI, unified LPDDR5X) + **Intel Arc 140T** (`0x7d51`, 8 Xe-cores / 128 XVEs, 8 MiB L2, XMX DPAS).
Baseline commit: `3d8811d` (`main`, `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, `-t 10`).

## 0. Baseline & Hardware Roofline Anatomy

### Active Model Geometry (`qwen35`)
- **48 GDN layers** (`E=5120, Hv=48, Hk=16, S=128, DI=6144, CC=10240, conv_k=4, gdn_v_grouped=1, FF=17408`):
  - `382.73M` ternary weights/layer
  - `1.97 MB` FP32 `ssm_alpha/beta`/layer (`94.4 MB` total)
  - `3.15 MB` FP32 state `M[48,128,128]`/layer (`151.0 MB` = **`302.0 MB` DRAM R+W/step**, always missing 24 MiB CPU L3 / 8 MiB GPU L2)
- **16 Global Attention layers** (`H=24, KV=4, D=256, q_gate=1, FF=17408`): `372.24M` ternary weights/layer.
- **Totals (`tg1`)**: `24.33B` trunk + `1.27B` `output.weight` (`[5120->248320]`, `PTQ1_0`, `had_block=128`) = **`25.60B` active weights (`51.20 GFLOPs/tok`)**.

### Baseline Performance (`3d8811d`, `-t 10`)
- **`tg32 = 12.54 tok/s` (`79.75 ms/tok`)**: `repack_ptq1_0` (`src/quant.c:2688`) expands `28 B/128w` (`1.75 bpw`) to `34 B/128w` (`2.125 bpw`) = `6.80 GB` active (`6490 MiB` total, **+1.20 GB / +21.4% bloat**). Including `alpha/beta` (`0.094 GB`) + GDN R+W (`0.302 GB`), `tg1` moves **`7.20 GB/tok` -> `90.2 GB/s` sustained** (~88% of ~102 GB/s CPU LPDDR5X ceiling), while 1T L2-cached `dot16_ptq1_0` (`34.8/41.4/119.3 ns/row`) implies ~`21.3 ms` pure compute across 6P+4E -> **~75% DRAM-BW bound + ~25% serial/GDN/barrier overhead**.
- **`MTP K=3 = 19.71 tok/s` (`--no-gpu`) / `17.07 tok/s` (`auto`)** (`174.5 ms/cycle`, ~3.44 tok/cycle at 87.6% accept): Costs **`2.19x` `tg1`** despite reading trunk weights once, due to `1.255 GB` per-step `conv_snaps` `memcpy` RFO traffic, duplicate NextN weight streaming, `ntok=3` kernel fallback, and single-threaded `alpha/beta` prep. `auto` mode regresses CPU MTP by **-13.4%** (`19.71 -> 17.07 tok/s`) due to `zeMemAllocHost` 4 KiB page-table / TLB overhead.
- **`pp512 = 125.81 tok/s` (`6.12 TFLOP/s`) & `pp4 GPU = 12.36 tok/s` (`323.6 ms`)**: `pp512` uses half-rate FP16 `k=16` DPAS (leaving 2x faster INT8 `k=32` XMX idle), launches `256` SLM-bound Hadamard kernels, writes `11.4 GB` of unfused FFN intermediates, and runs 48 sequential token-by-token GDN recurrences. `pp4..16` is crippled (`4.7x` off roofline) because only a `256x64` large-GRF `slm64` kernel exists.

---

## 1. `tg` & `MTP` (`n=1..4` Decode & Speculative Verify) Strategies

### TG-1: Zero-Bloat 5-Trit/Byte Unified USM Repack (`repack_ptq1_0_v5`, `1.75 bpw`) + `block_q8_128`
- **Bottleneck**: Expanding 5 trits/byte (`1.75 bpw`) to 4 trits/byte (`2.0 bpw` + scale = `2.125 bpw`) adds **`1.20 GB` of pure DRAM traffic per token** (~`12 ms/tok` at `100 GB/s`). Also, `dot16_ptq1_0` (`src/quant.c:2778`) converts `int32 -> fp32` every 32 cols (`QK_Q8=32`) even though `PTQ1_0` has 1 scale per 128 cols (`4x` excess float FMAs + `sigma` terms).
- **Mechanism**:
  - **Lossless 8-bit fixed-point base-3 unpack (identical on CPU AVX-VNNI and GPU Xe SWAR in shared USM)**: For $x = \sum_{p=0}^4 t_p 3^p \in [0, 242]$, store $w_0 = \lceil 256 x / 243 \rceil \in [0, 255]$. Because $256(3^k - 1) + 242 = 256 \cdot 3^k - 14 < 256 \cdot 3^k$ for all $k \in \{0..4\}$, 5 iterations of $3 w_i$ extract $t_p = \lfloor 3 w_i / 256 \rfloor \in \{0,1,2\}$ **bit-exactly** with zero LUTs or cross-lane shuffles.
  - **Tile layout** (`src/quant.c:2688`, `src/model.c:642`): Pack 30 of the 32 VNNI 4-byte quads per `8x128` block into `6 x 32B` YMM vectors of rescaled base-3 bytes (`192B`) + 2 quads in a `16B` 2-bit tail + `16B` FP16 scales = **`224 B` vs `272 B` (-17.6% weight bytes, `6490 -> 5345 MiB`)**.
  - **CPU & GPU decode**: In `dot16_ptq1_0` / `gemm16_ptq1_0_*`, split YMM into even/odd `epi16` lanes, compute `v3 = _mm256_add_epi16(v, _mm256_slli_epi16(v, 1))`, merge high bytes (`u_p` is directly `{0,1,2}`, needing zero `sub` before `vpdpbusd`). On GPU (`src/gpu.cl`), `lo = w & 0x00FF00FFu; hi = (w >> 8) & 0x00FF00FFu; lo3 = lo*3u; hi3 = hi*3u;` unpacks 4 trits/word in `uint32` SWAR with zero cross-byte carry, followed by `(u + 0x7f7f7f7fu) ^ 0x80808080u`.
  - **`block_q8_128`**: Quantize Hadamard-128 blocks once (`float d`, `int16 sigma`, `int8 qs[128]`), chaining 4 `vpdpbusd`s (`max |acc| = 128 x 2 x 127 = 32,512`, no `int32` overflow) per FP32 FMA.
- **Expected Gain**: **`+14–18% tg` (`12.5 -> ~14.6 tok/s`), `+12–15% MTP`**, `-1.14 GiB` RAM footprint. Medium complexity.

### TG-2: Zero-Copy MTP Verify (`conv_snaps` Elimination), `zeMemAllocHost` THP Fix, & `gemm16_ptq1_0_3`
- **Bottlenecks**:
  1. **`1.255 GB` RFO traffic in `lfm_forward_spec(n=4)` (`src/ops.c:1304`)**: `lfm_session_conv_bytes` is `156.9 MB/tok` (`151.0 MB` GDN `M` + `5.9 MB` conv). Saving 4 snapshots writes `627.6 MB` (`1.255 GB` write-allocate DRAM RFO = **`13–15 ms/cycle`**), **`conv_snaps[n-1]` is dead code** (never read in `src/main.c:1158-1182`), and `f->conv_snaps != NULL` forces `gdn_on_gpu = 0` (`src/engine.c:1660`).
  2. **`auto` mode -13.4% CPU MTP regression (`19.71 -> 17.07 tok/s`)**: `lfm_gpu_alloc_host` (`src/gpu.c:240-248`) clamps `ze_align` to `65536` (overriding `model.c:1111`'s `2 MiB` alignment) and allocates Level Zero DRM 4 KiB pages where `madvise(..., MADV_HUGEPAGE)` is a kernel no-op — forcing CPU threads to walk **1.66M 4-KiB PTEs** per pass instead of **3,245 2-MiB hugepages**.
  3. **`ntok=3` fallback (`src/quant.c:3114`)**: `gemm16_ptq1_0` splits `ntok=3` into `gemm16_ptq1_0_2 + dot16_ptq1_0` (2 passes over weights + 2x unpack ALU).
- **Mechanism**:
  - **Copy-on-Verify GDN rollback**: Keep two `151 MB` GDN buffers (`s->gdn` base + `e->gdn_verify` working) and log only post-conv `(qkv, dec, bet)` (`48L x 4 x 10.3K floats = 7.9 MB`, L3-resident) + tiny `5.9 MB` conv snapshots (`conv_snaps` only saves conv ring buffers, not `151 MB` GDN `M`). On full accept (`~67%` of steps), **pointer-swap `s->gdn <-> e->gdn_verify` (`0 bytes` copied)**. On partial rejection (avg `1.3` tokens), replay `ops_gdn_step` from `s->gdn` (`~1.5 ms -> ~0.5 ms` expected cost).
  - **Restore 2 MiB THP in `auto` mode**: Allocate `posix_memalign(2 MiB)` + `MADV_HUGEPAGE` host slabs and import into Level Zero via `zexDriverImportExternalPointer` (with fallback to `zeMemAllocHost` if unsupported), or allocate GDN/session state via hugepage `calloc` whenever `gdn_on_gpu` is inactive.
  - **Add zero-spill `gemm16_ptq1_0_3`** (`12` acc + `3` scratch YMMs in 16-reg AVX2 budget) and L1 K-strip-mine `gemm16_ptq1_0_large` (`K_TILE=1024`, `64 KiB` weights).
- **Expected Gain**: **`+12–16% MTP` (`+28%` in `auto` mode)**; **`+15–20%` on `pp3` / `K=2`**. Low complexity, zero accuracy risk.

### TG-3: Merge `lfm_mtp_on_accept` + `lfm_mtp_draft[0]`, Fix NextN `had_block`, & Shortlist Draft Head
- **Bottlenecks**:
  1. `lfm_mtp_on_accept` runs `mtp_run_qwen35(n = n_accept - 1)` (`~300 MB` NextN weights) and immediately after sampling `next_tok`, `lfm_mtp_draft` step `k=0` runs `mtp_run_qwen35(n = 1)` (`src/main.c:1169-1182`, `src/engine.c:2676, 2554`) — **streaming all NextN weights twice back-to-back** (~`4 ms` wasted).
  2. `ops_norm_quant` / `ops_quant` / `ops_ffn_gate_up_quant` (`src/ops.c:205,241,321,689`) gate fast paths on `f->m->had_block` instead of `qm->had_block`, disabling fused RMSNorm+Q8 and fused Gate+Up on NextN's `had_block=0` `Q4_0`/`Q8_0` weights.
  3. Steps `k=1,2` of `lfm_mtp_draft` stream the `338 MB` 248K `output.weight` twice (`676 MB` = `~7 ms`).
- **Mechanism**:
  - Buffer `accepted[0..n_accept-2]` in `e->mtp_pending` during `on_accept` (zero compute) and execute a **single `mtp_run_qwen35(n = n_accept)`** at `draft[k=0]` with `[accepted..., next_tok]`.
  - Clear `mf_model.had_block = 0` on the shallow `mf` struct in `mtp_run_qwen35` (`src/engine.c:2365`) or check `qm->had_block` so NextN uses fused `ops_norm_quant` + `ops_ffn_gate_up_quant`.
  - Optional lossless **Top-32K vocab shortlist** for draft steps `k >= 1` (`44 MB` vs `338 MB`, falling back to remaining rows only if `max_p < p_min`).
- **Expected Gain**: **`+10–14% MTP`** (~`9–11 ms` saved per speculative cycle). Low complexity; merged NextN pass + `mf` fix are bit-exact.

### TG-4: Fix Single-Threaded `ops_gdn_prep_alpha_beta` (`94.4 MB`), Dynamic P/E Scheduling, & L1-Tiled BF16 GDN State
- **Bottlenecks**:
  1. **Hidden 1-thread `94.4 MB` bug (`src/ops.c:157, 1145`)**: `ops_gdn_prep_alpha_beta` dispatches via `run_tokens`, which runs **single-threaded whenever `f->n < 4`**. During `tg1` (`n=1`) and `pp2/pp3`, thread 0 alone streams `94.37 MB` of FP32 `ssm_alpha/beta` across 48 layers (~`4.7 ms/tok` in `tg1`, `9–12 ms` in `pp2/3`) while 9 threads spin idle; at `n=4` (`grain=2`), only 2 threads run and read `94.4 MB` twice.
  2. **P/E straggler stall & L1d thrash in `ops_gdn_step` (`src/ops.c:1246`)**: Static `for (hv = tid; hv < 48; hv += 10)` assigns 5 heads to E-cores and 5 heads to P-cores, stalling P-cores by ~45% across 48 barriers. Outer `t` loop streams `64 KiB` FP32 `M` per `t`, exceeding 48 KiB Lion Cove L1d and re-fetching `M` `n` times from L2 during `n=4` verify.
- **Mechanism**:
  - Parallelize `ops_gdn_prep_alpha_beta` over `hv = 0..47` via `pool_next_guided` (processing all `t=0..n-1` per head in 1 weight read) and repack `ssm_alpha/beta` to **BF16/FP16** (`94.4 -> 47.2 MB`).
  - Switch `gdn_step_job` to `pool_next_guided`, tile `M` by `8` rows (`4 KiB` in registers/L1d across all `t=0..n-1`), and (in Bet 2) store `s->gdn` in **BF16** (keeping FP32 register accumulation across `t=0..n-1`), halving GDN DRAM R+W (`302 -> 151 MB/step`).
- **Expected Gain**: **`+7–10% tg` (~`5.5–7 ms/tok` saved), `+8–11% MTP`, `+20% pp2/pp3`**. Low-medium complexity.

### TG-5: Fused In-Register `Producer + Hadamard128 + Q8` & `PTQ1_0` `ops_ffn_gate_up_quant`
- **Bottleneck**: `mm_prep_tok` + `lfm_hadamard` + `quantize_q8` (`src/model.c:776`, `src/ops.c:566`) performs **7 separate load/store passes** over `2.36M` floats/token across 257 calls, runs 1-threaded at `n=1`, and adds 256 extra `pool_run` barriers at `n >= 2`. `ops_ffn_gate_up_quant` (`src/ops.c:689`) disables fused L1-resident Gate+Up whenever `had_block > 0`.
- **Mechanism**: Write `had128_q8_avx2` fusing producer (`rmsnorm * sign` / `silu(g)*u * sign` / `gdn_norm_gate` w/ `gdn_v_grouped` permute) + 6-stage butterfly in registers + `block_q8` output. Extend `ops_ffn_gate_up_quant` to step in 128-row tiles (`8 x gemm16_ptq1_0`), running `silu*up + had128_q8` in L1d before `w2`.
- **Expected Gain**: **`+3–5% tg`, `+5–7% MTP / pp4..16`**. Low-medium complexity, bit-exact.

---

## 2. `pp` (`n=4..512+` Prompt Processing) Strategies

### PP-1: Small-`M` `gemm_ptq1_0_xmx_slm8` & `slm16` (`mod_fast` 128-GRF) — Fixing the `pp4..16` Cliff
- **Bottleneck**: Only `gemm_ptq1_0_f16_xmx_slm64` exists (`256 rows x 64 tok/WG`, `local_size=128`, compiled in `g_ze.mod` with `-ze-opt-large-register-file` = half EU occupancy). At `pp4`, 93.75% of `M=64` DPAS lanes compute zeros, every WG zero-fills `15 KiB` of SLM across 272 K-barriers (`K=17408`), and `5120`-row matrices launch only 20 WGs across Arc 140T's 16-WG capacity — yielding **`323.6 ms` (`12.36 tok/s`) vs a `~65 ms` roofline**.
- **Mechanism**: Add `gemm_ptq1_0_q8_xmx_slm8` (`64 rows x 8 tok/WG`, `local_size=32`, `2 KiB` SLM) and `slm16` (`128 rows x 16 tok/WG`, `local_size=64`) to **`g_ze.mod_fast` (128-GRF, 2x occupancy)** in `src/gpu.cl` & `src/gpu.c:442`, mirroring `gemm_q4_xmx_slm8/16`. Add a GPU `PTQ1_0` head dispatch (`--gpu-head`) so `output.weight` (`338 MB`) doesn't stall on CPU at chunk end.
- **Expected Gain**: **`pp4` `12.4 -> ~55–62 tok/s` (`4.5x`), `pp8` `24.6 -> ~110–120 tok/s` (`4.6x`), `pp16` `41.1 -> ~170–190 tok/s` (`4.2x`)**; lowers `gpu_min_n` from `20 -> 4` and enables fast GPU MTP `n=4..8` verification. Low-medium complexity.

### PP-2: INT8 XMX DPAS (`gemm_ptq1_0_q8_xmx_slm64` w/ `k=128` Chained `int32` Accum) + 2D L2 Swizzling
- **Bottleneck**: `pp512 = 125.81 tok/s` (`6.12 TFLOP/s`) hits the FP16 XMX wall because `gemm_ptq1_0_f16_xmx_slm64` (`src/gpu.cl:6152`) converts every trit `char -> half` (64 ALU ops/step), runs half-rate `k=16` FP16 DPAS (~15.5 TFLOPS peak), reads `2x` SLM bytes, and executes XVE `float8` scale FMAs every 32 cols. `ptq1_0` also omits `ADAPTIVE_SWIZZLE_WG_T_R` (`src/gpu.cl:569`) and maps `group_id(0)=wg_r` fastest (`src/gpu.c:1197`), thrashing the 8 MiB GPU L2 (`8x` weight re-reads at `pp512`).
- **Mechanism**:
  - Use **`intel_sub_group_i8_i8_matrix_mad_k32`** against `block_q8_128` activations (**2x peak XMX throughput: ~31 TOPS**, safe because activations are Hadamard-128 Gaussianized, matching CPU Q8).
  - Unpacked `int8` trits `{-1,0,+1}` feed `mad_k32` directly; chain **4 `mad_k32` calls (`k=128`) into one `int8` (`int32x8`) accumulator** before a single `float8` scale FMA (`d_w * d_a`). Halves SLM footprint (`16 -> 8 KiB`), SLM reads, and K-loop barriers (`K_TILE=64`).
  - Enable `ADAPTIVE_SWIZZLE_WG_T_R(8)` + swap `(wg_t, wg_r)` grid order so concurrent WGs share `256`-row weight tiles in L2.
- **Expected Gain**: **`+45–65% pp128..512+` (`125.8 -> ~185–205 tok/s`)** standalone. Medium complexity.

### PP-3: Eliminate All 256 `hadamard_f16` Launches via Zero-SLM Subgroup-16 Epilogue Fusion
- **Bottleneck**: `hadamard_f16` (`src/gpu.cl:6328`) allocates `16 KiB` SLM (`smem[4096]`), launches `local_size=256` where **75% of lanes (`lid >= 64`) sit idle** for `block_size=128`, runs 8 SLM barriers, and fires **256 times/chunk** (`4.43 GB` redundant global R+W + 256 L0 walker barriers at `pp512`).
- **Mechanism**:
  - **Zero-SLM Subgroup-16 Hadamard128 + Q8 helper**: 1 subgroup (`16` lanes x `8` floats/lane = `128` elements) computes `span=1,2,4` in registers, `span=8,16,32,64` via 4 `intel_sub_group_shuffle_xor(v, mask)` calls (`mask=1,2,4,8`), and subgroup-reduces `max_abs` for `block_q8_128` (**0 SLM, 0 barriers**).
  - Fuse into all 4 producers (`src/engine.c:1600-1775`): (1) `rmsnorm` / `fused_add_rmsnorm` (`128`), (2) `gdn_norm_gate` with `gdn_v_grouped` (`48` — `S=128` = 1 subgroup/head), (3) `attn_flash_xmx_d256` epilogue (`16` — `D=256` = two 128-blocks/head), (4) FFN Gate+Up epilogue (`64`) -> **`256 -> 0` standalone Hadamard launches**.
- **Expected Gain**: **`+10–15% pp32..512`**, **`+15–20% pp8..24`**. Low-medium complexity.

### PP-4: Fused `gemm_ptq1_0_q8_gate_up_silu_had128` XMX Kernel
- **Bottleneck**: `PTQ1_0` lacks `gemm_q4_f16_gate_up_act_slm64` (`src/gpu.cl:4336`), so `engine.c:1763` writes `2 x [512, 17408]` FP32 `b0/b1` (`71.3 MB`), reads `71.3 MB` in `act_mul_f16`, and R+Ws `35.6 MB` in `hadamard` per layer = **`11.4 GB` redundant global DRAM traffic + 128 extra launches across 64 layers at `pp512`** (~`115 ms` wasted).
- **Mechanism**: In a 16-subgroup WG (`16 x 8 = 128` rows, exact `had_block=128` match), share the `A` SLM tile across both `w1` (gate) and `w3` (up) `PTQ1_0` weights (`8` acc regs each). After the K-loop, compute `SiLU(g)*u * sign`, transpose `[64 tok, 128 cols]` through the already-allocated `16 KiB` SLM, run subgroup-16 `had128 + q8_128`, and emit quantized `Q8` directly for `w2` (`ffn_down`).
- **Expected Gain**: **`+12–16% pp64..512+`** (`-11.4 GB` DRAM traffic, `-128` launches). Medium complexity.

### PP-5: Chunkwise Parallel WY Gated DeltaNet (`C=64`) on XMX + Strided `q_gate` Fusion
- **Bottleneck**: `gdn_recurrence_v2` (`src/gpu.cl:3196`) loops sequentially over `t = 0..511` (`512` serial dependent subgroup reductions + `128` SLM barriers per layer on XVE while XMX sits idle, ~`180–240 ms` across 48 layers at `pp512`, >15% once GEMMs speed up 2x). `split_q_gate` (`16` launches, `1.26 GB` R+W at `pp512`) can also be eliminated via strided `ld_q = 2*hd_l` in `attn_qk_prep_rope` + `attn_flash_xmx_d256`.
- **Mechanism**: Implement chunkwise WY Gated DeltaNet (`C=64`, matching `S=128`): per `(hv, chunk)` WG, solve the causal $64 \times 64$ unit-triangular $(I + \text{strictLower}(\beta \Gamma \odot K K^\top))^{-1}$ in SLM and execute the 4 `[64, 128]` / `[128, 128]` contractions ($K K^\top$, $U - W S_0^\top$, $O_{\text{inter}} + O_{\text{intra}}$, and $S_{\text{next}}$) via FP16/BF16 XMX `dpas` across `n_tok / 64` chunks.
- **Expected Gain**: **3–5x faster GDN recurrence (`+12–20%` end-to-end `pp512+` after PP-2..4)**. Medium-high complexity.

---

## 3. Prioritized Roadmap

- [x] **Bet 1 — Fix MTP & Small-Batch Bugs/Bottlenecks (TG-2 + TG-3 + TG-4 partial)** | *Low complexity, Immediate ROI*
  - Zero-copy Copy-on-Verify GDN rollback (`e->gdn_verify` + `e->gdn_log`, `-1.255 GB` RFO; `lfm_session_conv_bytes` reduced from `156.9 MB/tok` to `5.9 MB/tok`)
  - Merge `lfm_mtp_on_accept` + `lfm_mtp_draft[0]` NextN pass + `mf` `had_block=0` fix (`19c6968`)
  - Tested `zexDriverImportExternalPointer` on Arc 140T (`0x7d51`): `zeCommandListAppendMemoryCopy` succeeds, but `zeKernelSetArgumentValue` reads zeros on this driver; kept `zeMemAllocHost` for GPU-accessible buffers and applied `2 MiB` alignment + `MADV_HUGEPAGE` for host-only `>= 2 MiB` allocations
  - Parallelized `ops_gdn_prep_alpha_beta` over `hv` via `pool_next_guided` + `pool_next_guided` L1-tiled `ops_gdn_step` + zero-spill `gemm16_ptq1_0_3` (`19c6968`)
  - *Measured (`-t 10`, `balanced` profile)*: `pp3=14.13`, `pp16=15.52`, `tg32=9.17–9.35`, `auto pp128=72.28`, `MTP K=3` P1 `9.99` (`--no-gpu`, 81.9%) / `10.23` (`auto`, 81.9%), P2 `10.47` (`--no-gpu`, 87.6%) / `10.13 tok/s` (`auto`, 78.7%)
- [ ] **Bet 2 — Break the Memory Wall (`repack_ptq1_0_v5` 5-trit/byte + `block_q8_128` + BF16 GDN State, TG-1 + TG-4)** | *Medium complexity, Universal Gain*
  - Cuts active DRAM traffic per pass from `7.20 GB -> 5.80 GB` (`-19.4%`) across CPU and GPU USM
  - *Target*: **`tg32 -> ~15.5–16.5 tok/s`, MTP `-> ~31–35 tok/s`**, `-1.22 GiB` memory
- [x] **Bet 3 — Unlock INT8 XMX + Zero-SLM Hadamard Fusion for Prefill (PP-2 + PP-3 + PP-4)** | *Medium complexity, 2x `pp`*
  - `gemm_ptq1_0_q8_xmx_slm64` (`k=128` chained `mad_k32` + 2D L2 swizzle) + Subgroup-16 Hadamard epilogue fusion (`rmsnorm_f16_had128_q8`, `fused_add_rmsnorm_f16_had128_q8`, `gdn_norm_gate_had128_q8`) + fused `gemm_ptq1_0_q8_gate_up_silu_had128` (`-11.4 GB` DRAM, `-304` launches/chunk)
  - *Measured (`-t 10`, `performance` profile, AC)*: `pp128`: `--gpu --act-f16` `114.35` -> `--gpu --act-q8` `123.42` / `auto` **`125.25 tok/s`**; `pp512`: `--gpu --act-f16` `126.48` -> `--gpu --act-q8` **`140.19`** / `auto` **`140.04 tok/s`** (`pp16` `54.18`, `tg32` `13.00 tok/s`) with exact greedy parity across `--no-gpu`, `--gpu --act-f16`, `--gpu --act-q8`, and `auto`
- [ ] **Bet 4 — Small-`M` GPU XMX Kernels (`slm8`/`slm16` in `mod_fast` + `--gpu-head`, PP-1)** | *Low-Medium complexity*
  - Eliminates the `n=4..16` GPU cliff (`gpu_min_n` `20 -> 4`) and unlocks GPU MTP verification (`n=4..8`)
  - *Target*: **`pp4` `12.4 -> ~58 tok/s`, `pp8` `24.6 -> ~115 tok/s`, `pp16` `41.1 -> ~175 tok/s`**
- [ ] **Bet 5 — Chunkwise Parallel WY Gated DeltaNet (`C=64`) on XMX (PP-5)** | *Medium-High complexity*
  - Turns 48 serial token-by-token recurrences into XMX GEMMs for long-context prefill
  - *Target*: **`+15–25%` additional `pp512..pp4096` throughput** once Bet 3 lands
