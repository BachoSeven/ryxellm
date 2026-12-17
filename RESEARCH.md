# RESEARCH.md — Durable Hardware Knowledge & Dead-End Log

> **Append-Only Policy**: Agents and humans must **consult this file before starting optimization or architecture experiments** to avoid repeating known dead ends. Append new dated entries under **Append-Only Log**; never rewrite or delete past entries. If new hardware or a kernel breakthrough invalidates an earlier conclusion, append a superseding entry referencing the original.

---

## 1. Durable Platform & Hardware Knowledge

Reference platform: **Intel Core Ultra 7 255H** (Arrow Lake-H: 6 P-cores w/ private 3 MiB L2 + 8 E-cores in two 4 MiB L2 clusters + 2 LP-E cores with no L3, 24 MiB L3, AVX2 / AVX-VNNI) + **Intel Arc 140T iGPU** (`0x7d51`, 8 Xe2 cores / 128 XVEs, XMX DPAS, 8 MiB L2, shared LPDDR5X).

- **Measured Roofline Ceilings**: CPU sustained read bandwidth `~75–102 GB/s` (model/thermal dependent); Arc 140T XMX `~4.9 TFLOP/s` (FP16) and `~6.8–7.0 TFLOP/s` (INT8 DPAS).
- **Hybrid Core Pinning (`src/core/pool.c`)**: Deduplicate SMT siblings via `core_id`, exclude LP-E cores (no `index3` L3 cache in sysfs), place P-cores first, and interleave E-cores round-robin across distinct L2 clusters (`6P + 2E = 8` default). Avoids both barrier stragglers and L2 cluster contention while lowering thermal draw on large models.
- **Level Zero Shared-Memory Constraint**: `zeDeviceGetMemoryAccessProperties` reports `sharedSystemAllocCapabilities = 0` on this host — the GPU **cannot** read arbitrary `mmap`'d host memory directly; GPU weights must live in `zeMemAllocHost` (USM Host-Cached) slabs or be staged through a USM buffer.
- **USM `zeMemAllocHost` Page-Table Cost**: `zeMemAllocHost` uses 4 KiB pages (no THP), so CPU-only small-batch loops touching huge USM slabs incur extra TLB overhead compared to THP-backed `mmap`/aligned CPU buffers.
- **Source GGUF Page Eviction**: Calling `madvise(..., MADV_DONTNEED)` on source `mmap` ranges after repacking 2D weights into USM slabs immediately reclaims duplicate clean page-cache RSS without breaking fallback reads.
- **Intel Xe2 XMX Kernel Rules of Thumb**:
  - Contiguous `vstore8` + uniform hardware-transposing `intel_sub_group_block_read8` eliminates scattered SLM gathers (`+15%` GEMM, `1.6×–2.1×` wide-head `D=256/512` FlashAttention).
  - Reusing GEMM SLM tile buffers post-K-loop to emit quantized `block_q8` directly (`gate+up+act -> q8`, `gdn_norm_gate -> q8`) eliminates large FP32 intermediate round-trips.
  - Fusing residual add + next RMSNorm + Q8 quant (`fused_add_rmsnorm_q8`) cuts ~95 launches and global residual round-trips per 48-layer forward pass.
  - Small-batch GPU verify (`n = 4..8`) needs 128-GRF `slm8` kernels (100% EU occupancy) rather than 256-GRF `slm64` prefill kernels.
  - Adaptive 2D L2 workgroup swizzling helps only when quantized activations exceed the `8 MiB` GPU L2 (`n_tok >= 512 && K >= 6144`).

---

## 2. Append-Only Log — Dead Ends & Durable Findings

Entry format: `### [YYYY-MM-DD] Dead End|Finding: <short title>` with **Target**, **Attempted**, **Observed**, and **Takeaway**.

### [2026-11-15] Dead End: Scheduling All 16 Logical Cores (Including LP-E Cores)
- **Target**: CPU decode thread pool (`src/core/pool.c`).
- **Attempted**: Running 16 worker threads across 6P + 8E + 2 LP-E cores on `LFM3-1.7B` decode.
- **Observed**: Unpinned TG collapsed `-44%` (`60+ → 33.9 tok/s`) because per-layer barriers wait on the much slower SoC LP-E cores.
- **Takeaway**: Never include L3-less LP-E cores in default worker discovery; default to `n_pcores + n_e_l2_clusters` (`6P + 2E`) with round-robin L2-cluster E-core ordering.

### [2026-11-18] Dead End: Pre-DPAS Register Dequantization (`Q4_0 -> FP16`) for Peak Prefill
- **Target**: XMX prefill GEMM (`gemm_q4_f16_xmx_slm64` vs `gemm_q4_xmx_slm64`).
- **Attempted**: Dequantizing `Q4_0` to FP16 in registers to accumulate via `dpas.f16.f16` as a faster replacement for INT8 DPAS.
- **Observed**: Hit `3.3–3.5 TFLOP/s` (`0.50×` of INT8 `6.8–7.0 TFLOP/s`) due to the 2:1 INT8:FP16 DPAS hardware rate and doubled SLM footprint (`32 KiB` vs `18 KiB`, halving occupancy to 4 threads/EU).
- **Takeaway**: Keep `--act-f16` as the default for numerical parity and zero extra weight memory, and `--act-q8` (INT8 DPAS) for peak `pp1024` throughput—do not expect FP16 DPAS to match INT8 DPAS compute ceilings.

### [2026-11-18] Dead End: Unconditional 2D L2 Workgroup Swizzling for Small `K`
- **Target**: XMX GEMM workgroup scheduling (`src/gpu/cl/`).
- **Attempted**: Applying 2D super-column L2 swizzling across all `K` dimensions.
- **Observed**: Improved `K >= 6144` (`ffn_down`, `1.41×` at `n=1024`), but hurt weight sharing for `K <= 4096` where activations already fit inside the `8 MiB` L2 cache.
- **Takeaway**: Gate 2D L2 swizzling strictly to `n_tok >= 512 && K >= 6144`.

### [2026-11-20] Dead End: Intra-Matmul CPU + GPU Work Splitting
- **Target**: Low-batch speculative verify (`n = 4..5`, `ops_mm`).
- **Attempted**: Splitting rows of a single `ops_mm` call concurrently across CPU AVX-VNNI and Arc XMX.
- **Observed**: Suffered LPDDR5X row-buffer contention and synchronization overhead, losing to clean single-device dispatch.
- **Takeaway**: Route whole batches (`n >= gpu_min_n`) to the GPU using 128-GRF `slm8` kernels while parking CPU workers cleanly (`WAITPKG`/futex).

### [2026-11-21] Dead End: Opt-In Gemma-4 GPU Output Head & Fused CPU MTP Assistant FFN
- **Target**: Gemma-4 12B TG1024 MTP (`--gpu-head`, `XELLM_MTP_FUSED_FFN=1`).
- **Attempted**: (1) Offloading the 262K-vocab output head to GPU; (2) fusing assistant gate/up + activation + Q8 quant into one pool job.
- **Observed**: (1) `--gpu-head` regressed median TG1024 (`17.47 → 16.95 tok/s`); (2) `XELLM_MTP_FUSED_FFN=1` regressed TG1024 (`23.15 → 21.39 tok/s`).
- **Takeaway**: Keep both paths opt-in (default off); repacked CPU VNNI output head (`output_qm`) + standard assistant FFN remain faster.

### [2026-11-29] Dead End: Bonsai 2.5 27B Exact-Projection MTP Micro-Optimizations
- **Target**: Bonsai-2.5-27B (`PTQ1_0`) NextN MTP decode (`TG512`).
- **Attempted**: Optimizing the MTP projection step in isolation.
- **Observed**: No end-to-end gain (`24.65 → 24.38 tok/s`); phase profiling showed `82.6%` of decode time is spent in target verification (`48.9%` in target FFN projections), not MTP projection.
- **Takeaway**: Always check `--profile` phase shares first; only target verification/FFN bandwidth moves the needle on Bonsai MTP.

### [2026-12-10] Dead End: `_MM_HINT_NTA` Streaming Prefetch on Qwen4 MoE Weights
- **Target**: CPU `B=1` MoE dot kernels (`dot4_iq4_xs_q8`, `dot4_q4_K_q8` in `src/core/quant.c`).
- **Attempted**: Replacing `_MM_HINT_T0` with `_MM_HINT_NTA` to avoid evicting `60 MB` GDN states from L2/L3 while streaming `~545 MB/tok` of routed experts.
- **Observed**: Regressed Qwen4 `tg128` (`22.23 → 22.04 tok/s`, median of 3).
- **Takeaway**: Keep `_MM_HINT_T0` on Arrow Lake-H; `_MM_HINT_NTA` hurts sequential quantized dot-product prefetching more than it saves in L3 state residency.

### [2026-12-11] Dead End: GPU `n=1` Decode (`--gpu-tg`) for Unstaged `mmap` MoE Models
- **Target**: Qwen4-35B-A3B `B=1` decode (`src/gpu/cl/gemv.cl`, `--gpu-tg`, `--gpu-head`).
- **Attempted**: Offloading single-token MoE + shared expert GEMVs to Arc 140T (`sg_size=16` subgroup reduction) to cut CPU thermal load.
- **Observed**: Warm `tg128` dropped `21.28 → 8.30 tok/s` (`0.39×`) because `sharedSystemAllocCapabilities = 0` forces `~510 MB/tok` per-token CPU→USM staging of `mmap`'d experts; late sustained package temp improved only `1 °C` (`65 → 64 °C`, though peak dropped `84 → 71 °C`), and adding `--gpu-head` worsened both speed (`6.03 tok/s`) and peak temp (`97 °C`).
- **Takeaway**: Keep `--gpu-tg` opt-in (default off). GPU `B=1` MoE decode is non-viable on Level Zero devices without direct host-mmap visibility (`sharedSystemAllocCapabilities`) or full resident USM expert weights.
