# Performance & Hardware Research

Empirical benchmarks and performance characteristics for **xellm** on modern hybrid x86-64 CPU and Intel Arc iGPU architectures.

---

## 1. Environment & Test Platform

- **Processor**: Intel Core Ultra 7 255H (Arrow Lake-H, 16 logical cores)
  - 6 P-Cores (Performance)
  - 8 E-Cores (Efficient)
  - 2 LP E-Cores (Low Power Island on SoC tile)
- **Caches**: L1d 480 KiB, L1i 768 KiB, L2 28 MiB, L3 24 MiB
- **SIMD Kernel**: `AVX-VNNI` / `AVX2`
- **Model**: Full 1.7B parameter synthetic LFM3 architecture (`build/synth-full.gguf`, 287 tensors, 1.729B params, Q4_0 / Q8_0 weights)

---

## 2. Token Generation (TG) Scaling vs. Thread Count

Measured using `xellm bench --pp 0 --tg 64 --reps 3 build/synth-full.gguf` across thread counts (1 to 16), comparing unpinned vs. pinned (`--pin`) worker threads.

| Threads | Unpinned TG (tok/s) | Pinned TG (tok/s) | Speedup vs 1T | Notes |
|:-------:|:-------------------:|:-----------------:|:-------------:|:------|
| **1**   | 22.20               | 22.94             | 1.00×         | Single-thread baseline |
| **2**   | 29.11               | 29.18             | 1.31×         | Dual P-core |
| **3**   | 38.74               | 38.95             | 1.74×         | 3 P-cores |
| **4**   | 45.00               | 45.20             | 2.02×         | 4 P-cores |
| **5**   | 50.03               | 50.81             | 2.25×         | 5 P-cores |
| **6**   | 52.94               | 53.48             | 2.38×         | Full P-core saturation |
| **8**   | 55.77               | 58.28             | 2.58×         | 6 P-cores + 2 E-cores |
| **10**  | 56.27               | 59.73             | 2.65×         | 6 P-cores + 4 E-cores |
| **12**  | 60.57               | 58.80             | 2.68×         | 6 P-cores + 6 E-cores |
| **14**  | 53.82               | **62.04**         | **2.76×**     | **Peak**: 6 P-cores + 8 E-cores (`-t 0` auto default) |
| **16**  | 33.94               | 55.78             | 1.52× / 2.48× | Stragglers on 2 LP E-cores collapse barrier sync |

### Key Findings
1. **Memory Bandwidth & Core Saturation**:
   Single-batch decode is predominantly memory-bandwidth and latency bound. Throughput scales from ~23 tok/s on 1 thread up to ~53 tok/s across the 6 P-cores (~2.3× speedup).
2. **Hybrid E-Core Contribution**:
   Adding the 8 standard E-cores (threads 7–14) yields an additional ~15% throughput, peaking at **62.04 tok/s** with affinity pinning.
3. **LP E-Core Penalty (16 Threads)**:
   At 16 threads without thread pinning, the OS scheduler places worker threads across the two ultra-low-power SoC LP E-cores. Because matrix-vector multiplications synchronize across threads per layer via barrier, the slower LP E-cores become severe stragglers, degrading performance from **60+ tok/s down to 33.94 tok/s** (-44%).
4. **Optimal Auto-Thread Selection**:
   The engine's automatic thread detection (`-t 0`) targets 14 fast cores (6 P + 8 E), avoiding the LP E-cores.

---

## 3. Prefill (PP) Micro-Batch Chunk Size (`--batch`)

Measured using `xellm bench --pp 512 --tg 0 --reps 3 build/synth-full.gguf` across chunk sizes $B \in [32, 512]$ with 16 worker threads:

| Batch Size ($B$) | PP Throughput (tok/s) | Scratch Buffer Footprint | Notes |
|:----------------:|:---------------------:|:------------------------:|:------|
| **32**           | 143.11                | ~0.5 MiB                 | Under-saturates GEMM/AVX-VNNI register blocks |
| **64**           | 171.87                | ~1.0 MiB                 | Good efficiency for ultra-low memory targets |
| **128**          | **198.36**            | **~2.0 MiB**             | **Codebase Default**: Sweet spot for L2/L3 cache |
| **256**          | 212.34 (+7.0%)        | ~4.0 MiB                 | Approaching peak compute roofline |
| **512**          | 228.78 (+15.3%)       | ~8.0 MiB                 | Highest throughput; 4× scratch activation memory |

### Why 128 is the Default Chunk Size
- **L2/L3 Cache Locality**: At $B = 128$, activation buffers, quantized activation blocks (`block_q8`), and intermediate projection scratch fit completely within per-core L2 cache (up to ~2–3 MiB).
- **GEMM Vector Packing**: Matrix multiplication kernels (`dot8x4_q4`) process 8 rows of weights against 4 tokens simultaneously. Multiples of 32 and 128 align with AVX2 vector widths and thread work distribution.
- **Latency & Streaming Interactivity**: Micro-batches of 128 tokens forward in under ~0.6 seconds, keeping prompt evaluation responsive and allowing fine-grained progress ticker updates (`[pp [████░░░░░░] cur/total]`) without stall pauses.

---

## 4. Intel Arc 140T (Xe2 / Level Zero XMX) GPU Prefill Findings

Measured on **Intel Core Ultra 7 255H** integrated GPU (`0x7d51`, 8 Xe2 cores / XMX, `8 MiB` L2 cache, `-cl-std=CL2.0 -ze-opt-large-register-file`).

### 4.1 INT8 DPAS vs. FP16 DPAS (`4096x4096`)
- **INT8 DPAS (`gemm_q4_xmx_slm64`) outperforms FP16 (`gemm_f16_systolic_64x128`)** by ~1.37x at `n=1024` (`6,826 GFLOP/s` on `Q4_0` and `6,972 GFLOP/s` on `Q8_0` vs. `4,813 GFLOP/s` FP16 systolic; `4,998 GFLOP/s` peak FP16 at `n=512`), while avoiding the extra `fp16_b_buf` weight memory footprint (`~2x` smaller activation and weight traffic).
- **Pre-DPAS Weight Dequantization (`Q4_0 -> FP16`) is Not Competitive**: Prototyping `gemm_q4_f16_xmx_slm64` (dequantizing `Q4_0` to FP16 in registers to accumulate directly into `float8` inside `dpas.f16.f16`) hit only `3,290–3,474 GFLOP/s` (`0.50x` of INT8 `gemm_q4_xmx_slm64`), limited by the 2:1 INT8:FP16 DPAS hardware rate and doubled SLM footprint (`32 KiB` vs. `18 KiB`, reducing occupancy to `4` threads/EU).
- **XVE ALU Roofline in INT8 DPAS**: `ocloc` GEN ISA disassembly shows zero GRF register spills (`grf_count: 256`, `spill_size: 0`), with post-DPAS `int32 -> fp32` conversion and per-block `da * ws` scaling emitting 24 SIMD8 vector instructions per `dpas.s8.s8.8x8`.

### 4.2 SLM Access, Output Fusion, and 2D L2 Workgroup Swizzling
- **Uniform SLM Block Reads (`intel_sub_group_block_read8`)**: Replacing stride-8 scattered SLM writes + lane-indexed `vload8` gathers (`load.slm.d32x8`) with contiguous `vstore8` writes and uniform hardware-transposing block reads (`load.slm.d32x32t` in SIMD8) eliminated SLM gather instructions across all quantized GEMMs (`Q8_0` `4096x4096` `n=1024`: `6,029 -> 6,972 GFLOP/s`, `+15.6%`).
- **Zero-Extra-SLM Fused `block_q8` Output (`gemm_q4_gate_up_act_slm64` & `gdn_norm_gate`)**: Reusing `slm_q[8][512]` after the K-loop as a `64x64` float staging buffer lets each WG write quantized `block_q8` (`store_q8_block4`) directly for `ffn_down`, eliminating both the intermediate FP32 buffer write (`60 MiB` at `n=1024`) and a separate `quant_q8` launch (`1.39x–1.42x` at `n=32`, `1.08x–1.10x` at `n=512–1024` for FFN Gate+Up+Act+Quant).
- **Adaptive 2D L2 Workgroup Swizzling (`8 MiB` L2 Threshold)**: When `n_tok >= 512` and `K >= 6144` (`ffn_down`), quantized activations (`qa`) exceed the `8 MiB` L2 cache (`7.9–19.7 MiB`) and thrash across `wg_r`. Grouping token-tile WGs into super-columns (`G = 4` or `G = 8`) keeps each active pass inside L2 (`2048x7680` FFN at `n=1024`: `19.15 -> 13.58 ms`, `1.41x`), while skipping swizzling for `K <= 4096` avoids hurting weight sharing when `qa` fits in L2.
- **Wide-Head FlashAttention & GDN (`D=256/512`, `9dbd036`)**: Switching `attn_flash_xmx_d256`/`d512` to 128-thread workgroups with `intel_sub_group_block_read8` SLM reads accelerated `n=1024` attention to `4.14 ms` (`D=256 SWA`, `1.58x`) and `10.99 ms` (`D=512`, `2.11x`). Together with fused `gdn_norm_gate -> block_q8` and 2-row-per-subgroup `gdn_recurrence_v2`, end-to-end prefill (`depth=0`) reaches **`2,000.21 tok/s`** (`LFM3-1.7B pp1024`), **`288.06 tok/s`** (`gemma-4-12B pp512`), and **`422.56 tok/s`** (`Qwen3.5-9B pp1024`).

---

## 5. Gemma-4 12B Hybrid CPU+GPU Speculative MTP & Arrow Lake-H Topology Findings

Empirical findings on **Gemma-4 12B QAT (`Q4_K_XL`)** with companion 4-layer `gemma4-assistant` MTP on **Core Ultra 7 255H** (`6` P-cores + `8` E-cores + `2` LP-E cores + `8` Xe2 cores).

### 5.1 L2-Cluster-Aware Hybrid CPU Thread Policy (`6P + 2E = 8` Threads)
- **Sysfs Cache Topology**: On the 255H test system, `cpu0..5` (P-cores, `highest_perf=82`) each have a private **`3 MiB`** (`3072K`) L2 cache, `cpu6..9` and `cpu10..13` (E-cores, `highest_perf=62`) share two **`4 MiB`** (`4096K`) L2 clusters (`l2=2` and `l2=3`), and `cpu14..15` (LP-E cores, `highest_perf=25`) have no L3 cache (`index3` absent).
- **Round-Robin E-Core Cluster Pinning**: `pool_discover_cpus` (`src/core/pool.c`) deduplicates SMT siblings via `core_id`, places L3-attached P-cores first, and interleaves E-cores round-robin across distinct L2 clusters (`cpu6`, `cpu10`, `cpu7`, `cpu11`, ...). Selecting **`n_pcores + n_e_l2_clusters = 8`** threads by default (`6P + 2E`) gives each active E-core an uncontended `4 MiB` L2 cluster while still saturating memory bandwidth for large models.
- **Large-Model vs Small-Model Scaling**: Unlike `LFM3-1.7B` (where `8` threads at `88.88 tok/s` matches `14` threads at `89.34 tok/s`), on `Gemma-4-12B` (`Q4_K_XL`, `--pp 5 --tg 32 --reps 3`), **`-t 8` (`14.50 tok/s` `tg32` with fused FFN)** outperforms **`-t 14` (`13.64 tok/s` `tg32`)** by **`+6.3%`** while lowering CPU package power draw and thermal buildup on battery (`Discharging`).

### 5.2 Repacked 262K-Vocab LM Head, Fused CPU FFN & 64-Token KV Sharding
- **Repacked Vocabulary Head & Vectorized Softcap (`5b29b1d`)**: Repacking the `262144 × 3840` `output.weight` into 8-row VNNI `qmat` tiles (`output_qm`) with `mm_dot16`/`mm_gemm16` (`max_g=64`), AVX2 `softcap256_ps`, vectorized greedy `argmax`, and deferring `mtp_post_proj_gemma4` until after `p_min` filtering lifted Gemma-4 12B non-MTP `tg1024` from `9.17` -> `10.82 tok/s` and baseline MTP `tg1024` to `16.07 tok/s`.
- **Single-Token Fused CPU FFN (`ops_ffn_gate_up_quant`) & Dynamic 64-Token KV Sharding**: Enabling `ops_ffn_gate_up_quant` by default for single-token CPU decode (`n=1`, combining `gate` + `up` + GeGLU/SiLU + `block_q8` output) and sharding low-`NG`, wide-head (`D >= 256`) single-token attention across `XELLM_KV_MIN_CHUNK = 64` KV slices (`src/core/ops_attn.c`) raised `-t 8` `tg32` on Gemma-4 12B from `13.84` -> **`14.50 tok/s` (`+4.8%`)**.

### 5.3 Low-Batch (`n >= 4`) Level Zero XMX Verification & `fused_add_rmsnorm_q8`
- **Whole-Batch GPU Verify (`n >= gpu_min_n = 4`) vs Intra-Matmul Split**: Concurrent CPU+GPU splitting inside a single `ops_mm` call suffers LPDDR5X row-buffer contention, whereas routing whole `n = 4..5` speculative verification batches onto the Intel Arc iGPU via conflict-free `intel_sub_group_block_read8` `slm8` kernels + `gemm_q4_gate_up_act_slm8` compiled in 128-GRF `g_ze.mod_fast` (100% EU occupancy, `f2be487`) raised `tg1024` MTP throughput from `16.07` -> **`18.79 tok/s`** while CPU workers sleep (`WORKER_GPU_SPIN_ITERS`).
- **Residual + Next RMSNorm + Quant Fusion (`fused_add_rmsnorm_q8`)**: Fusing `postnorm_res_scale` with the subsequent sub-layer's `rmsnorm_quant` in `run_chunk` (`src/gpu/cl/`, `src/core/engine.c`) eliminates 95 kernel launches and 95 global-memory round-trips of the residual tensor `e->x` across a 48-layer `gpu_pipe` forward pass (`n >= 4`).

### 5.4 Source GGUF Page Eviction After Repacking (`MADV_DONTNEED`)
- Because all 2D layer matrices are repacked into page-aligned Level Zero USM Host-Cached slabs at load time (`src/core/model_repack.c`), calling `madvise(..., MADV_DONTNEED)` on the source GGUF `mmap` ranges of repacked matrices (excluding `token_embd.weight`) immediately releases duplicate clean file-backed page-cache pages from RSS on shared-memory laptops while remaining transparent to on-demand page faults if fallback paths read `qm->w`.

### 5.5 End-to-End Gemma-4 12B `tg1024` Comparison (`0c54e14`)
- **Battery Thermal Stability (`6P + 2E = 8` Threads)**: Running the standard 1024-token `gemma-4-12B QAT UD-Q4_K_XL` (`ctx=2048`, `temp=0`, `--think`) benchmark on battery power (`Discharging`) with `-t 0` (`8` threads) raised package temperature (`x86_pkg_temp`) only **`54 °C -> 58 °C`**, completely avoiding thermal throttling.
- **Throughput Summary (`0c54e14` vs Baseline & `llama.cpp`)**:
  - **`xellm` (MTP, `0c54e14`, `-t 8`)**: **`23.84 tok/s`** (`42.95 s` wall, **`244.44 tok/s` prefill**, `686/1144 = 60.0%` MTP acceptance; **`23.99 tok/s`** with `XELLM_MTP_FUSED_FFN=0` in matched `51 -> 57 °C` run).
  - **`xellm` (MTP, `f2be487` / earlier `main`)**: `18.79 tok/s` (`54.50 s` wall, `225.43 tok/s` prefill) -> **`+26.9%` faster**.
  - **`llama.cpp` (Vulkan, MTP, `f2f85fb3`)**: `16.48 tok/s` (`63.26 s` wall, `102.62 tok/s` prefill) -> **`+44.7%` faster TG (`2.38×` PP)**.
  - **`llama.cpp` (SYCL, MTP, `f2f85fb3`)**: `14.65 tok/s` (`71.94 s` wall, `56.03 tok/s` prefill) -> **`+62.7%` faster TG (`4.36×` PP)**.
