# Performance Optimization Plan

Roadmap of high-leverage CPU, GPU (`--act-f16` default), KV-cache, and runtime optimizations identified from inspecting the forward pass, kernels, and Level Zero backend.

---

## Summary Table

| Track | Target Workloads | Key Files | Expected Impact |
|---|---|---|---|
| **1. `--act-f16` GPU Tiles, L2 Swizzle & Fusion** | Prefill (`pp16`–`pp1024`), MTP verify (`n=4..8`), Gemma-4 `Q4_K_XL` | `src/gpu.c`, `src/gpu.cl`, `src/engine.c` | Higher EU occupancy on small batches; major DRAM bandwidth reduction on `pp1024`; fused Gemma-4 FFN |
| **2. Qwen3.5 GDN Single-Token CPU Fusion** | Qwen3.5 `tg` (`24/32` GDN layers) | `src/ops.c`, `src/engine.c` | Eliminates 4 single-threaded stages & barriers per GDN layer during `n=1` decode |
| **3. CPU Decode Attention, Barriers & RoPE** | All models `tg` (especially Gemma-4 `D=512` & long ctx) | `src/ops.c`, `src/engine.c` | 4× fewer V unpacks, register-resident `P @ V`, cached `cos`/`sin`, ~2 fewer barriers/layer |
| **4. Optional `Q8_0` KV Cache** | Long-context `tg` & GPU FlashAttention (`D=128/256/512`) | `src/engine.c`, `src/ops.c`, `src/gpu.cl`, `src/main.c` | ~1.88× lower KV memory traffic; AVX-VNNI `dpbusd` `Q_q8 × K_q8` in Flash-Decoding |
| **5. `Q6_K` Repack, GPU NextN MTP, ZE Overhead & Vision** | `Q6_K` heads/models, Qwen3.5 MTP, `mmproj` ViT | `src/model.c`, `src/ops.c`, `src/engine.c`, `src/gpu.c`, `src/vision.c` | Multi-row `Q6_K` SIMD/XMX, GPU MTP prefill/accept, lower host submit cost, ~5–10× faster ViT |

---

## 1. Default `--act-f16` GPU Path: Small-Batch Tiles, L2 Swizzling & Non-`Q4_0` FFN Fusion

Target files: `src/gpu.c:1076-1179`, `src/gpu.cl:3820-4440`, `src/engine.c:981-988`.

- **Small-Batch `slm8` / `slm16` / `slm32` Kernels**:
  - `gpu_mm_q_f16_batch` (`src/gpu.c:1076-1129`) dispatches only 256-GRF `slm64` (`256×64`) kernels regardless of `n_tok`, whereas INT8 `Q8` (`gpu_mm_same_type` at `src/gpu.c:554-574`) switches to 128-GRF `slm8` (`64×8`, 100% EU occupancy) for `n<=8` and `slm16`/`slm32` for small prefill.
  - Add `gemm_*_f16_xmx_slm8`, `slm16`, and `slm32` variants (`mod_fast` 128-GRF for `slm8`) so `n=4..8` MTP verification and `pp16` achieve full EU occupancy and less wasted tile padding.
- **Adaptive 2D L2 Workgroup Swizzling (`8 MiB` iGPU L2)**:
  - `gpu_mm_q_f16_batch` currently launches `(cum_wg, ceil(n_tok/64))` (`src/gpu.c:1121-1125`, row-major), which re-streams the `16–45 MiB` weight matrix $W$ from DRAM across every 64-token slice (`16×` at `pp1024`). Meanwhile, naive token-major order re-streams `15–30 MiB` FP16 activations $A$ (`> 8 MiB` L2) on `ffn_down`.
  - Switch the grid order to `(ceil(n_tok/64), cum_wg)` and apply `ADAPTIVE_SWIZZLE_WG_T_R` (`src/gpu.cl:566-586`) across `gemm_*_f16_xmx_slm64` (`src/gpu.cl:3820-4332`), retuning the stripe width `G=4` / `G=8` for FP16's `2 B/elem` activation footprint (`~1.6×` larger than `Q8_0` at `1.25 B/elem`):

```text
Row-major (W re-read 16x)       Token-major (A > 8 MiB thrashes)   2D Swizzle (G=4/8 fits in 8 MiB L2)
wg_t: 0..15 outer               wg_t: 0  1  2  3  4  5  6  7       wg_t:  0  1  2  3 |  4  5  6  7
W streamed once per 64 toks     wg_r 0 [1  2  3  4  5  6  7  8]    wg_r 0 [1  2  3  4] [ 9 10 11 12]
                                wg_r 1 [9 10 11 12 13 14 15 16]    wg_r 1 [5  6  7  8] [13 14 15 16]
```

- **Non-`Q4_0` Fused Gate+Up+Act (`f16`)**:
  - `src/engine.c:981-988` only fuses `gate+up+act -> f16` when both weights are `GT_Q4_0`. Mixed/non-Q4_0 models (`gemma-4-12B QAT UD-Q4_K_XL` using `Q4_1`/`Q5_K`) fall back to two GEMM launches plus global FP32 `b0`/`b1` writes and `act_mul_to_f16`.
  - Add `gemm_q4_1_f16_gate_up_act_slm64`, `gemm_q5_k_f16_gate_up_act_slm64`, and an `slm8` variant of `gemm_q4_f16_gate_up_act` (supporting `Q4_0`, `Q4_1`, and `Q5_K`) so MTP verify (`n=4..8`) and prefill keep intermediate gate/up products in registers.

---

## 2. Qwen3.5 GDN Single-Token CPU Parallelization & Fusion

Target files: `src/ops.c:156-160`, `952-987`, `1070-1183`, `src/engine.c:1078-1086`.

- For `n=1` decode across Qwen3.5's `24/32` GDN layers:
  - `run_tokens` (`src/ops.c:156-160`) short-circuits `f->n < 4` onto thread `0`, running `job_gdn_prep` (which also redundantly recomputes `rmsnorm(e->x)` even though quantized activations exist), `job_gdn_l2_qk`, `job_gdn_norm_gate`, and `job_quant` single-threaded while worker threads spin.
  - `ops_gdn_conv_silu_qk` (`src/ops.c:1070-1079`) also runs `gdn_conv_range` single-threaded for `f->n <= 2`.
- **Plan**:
  - Reuse the already-normalized activation vector in `job_gdn_prep` and shard `Hv` / channel ranges across worker threads when `n == 1` (instead of waiting on thread 0).
  - Fuse `gdn_conv_silu` + `l2_norm_qk` + `gdn_step` + `gdn_norm_gate` into a single `hv`-sharded `pool_run` job (keeping each head's conv history, Q/K/V slice, recurrence state, and normalized gated output local to one worker thread in L1/L2), followed by parallel `quant_q8`.

---

## 3. CPU Decode Attention Register Residency, Barrier Reduction & RoPE Caching

Target files: `src/ops.c:1231-1253`, `1487-1517`, `1755-1774`, `src/engine.c:1023-1249`.

- **Register-Resident `P @ V` in `attn_chunk_tile_tg1`**:
  - In `src/ops.c:1755-1774`, the `P @ V` accumulation loop iterates over keys `k` outside `r = 0..nh-1`, unpacking `vp` with `_mm256_cvtph_ps` `nh` (`4×`) times per key and loading/storing `acc_out[r]` on every key instead of holding 8 YMM accumulators in registers across `k` like `attn_chunk_tile` (`src/ops.c:1487-1517`).
  - Hoist `vp` FP16->FP32 conversion into a small L1-resident sub-tile (matching `attn_chunk_tile`), and keep `acc_out` in YMM registers across the inner key sub-tile loop.
- **RoPE `cos`/`sin` Table Caching**:
  - `job_qk` (`src/ops.c:1231-1253`) evaluates scalar `cos()`/`sin()` for every `r2` pair in every attention layer (`f->pos0` is constant across layers in a single-token step).
  - Precompute/cache `(cs, sn)` once per unique `(rope_base, rope_dim)` at step entry (shared across all layers matching those RoPE parameters).
- **CPU Barrier Elimination**:
  - Fuse `attn_tg_reduce` (`src/ops.c:1894-1917`) with `quant_q8` to avoid a separate `pool_run` + `ops_quant` roundtrip on single-token decode.
  - Add a fused CPU `ops_postnorm_res_norm_quant` helper combining `postnorm_res` and the subsequent sub-layer `norm_quant` (mirroring GPU `fused_add_rmsnorm_q8`), eliminating ~2 `pool_run` barriers per layer on CPU `tg` and MTP steps.

---

## 4. Optional `Q8_0` KV Cache

Target files: `src/engine.c`, `src/ops.c`, `src/gpu.cl`, `src/main.c`.

- Long-context decode (especially Gemma-4 `D=512` global attention layers) is LPDDR5x-bandwidth-bound streaming FP16 K/V rows (`2 B/elem`).
- Add a symmetric `--kv-q8` / `--no-kv-q8` (`LFMX_KV_Q8`) mode storing K and V in `block_q8_0` (`34 B` per 32 dims = `1.0625 B/elem`, **~1.88× smaller** than FP16):
  - Enables AVX-VNNI / AVX2 integer dot products (`Q_q8 × K_q8` via `dpbusd`) in `attn_chunk_tile_tg1` instead of FP16->FP32 unpacking + FMA.
  - Halves KV read traffic in GPU FlashAttention (`attn_flash_xmx*`) for `D=128/256/512`.
  - Keep `--kv-f16` as the lossless default and validate perplexity / KL divergence against `tools/verify_sycl_oracle.py`.

---

## 5. `Q6_K` Repack, GPU NextN MTP, Level Zero Launch Caching & GPU Vision

Target files: `src/model.c:652-654`, `src/ops.c:739-744`, `src/engine.c:1515-1589`, `src/gpu.c:598-615`, `src/vision.c:899-1147`.

- **`Q6_K` 8-Row Repacking & Kernels**:
  - `src/model.c:652-654` excludes `GT_Q6_K` from `qmat` repacking, leaving `head_job` (`src/ops.c:739-744`) on a 1-row-at-a-time CPU `dot_q6_K_q8K` loop with no `dot8`/`dot16` reuse and no GPU XMX support.
  - Add `repack_q6_K`, AVX-VNNI/AVX2 `dot8_q6_K`/`dot16_q6_K`/`gemm8_q6_K`, and `gemm_q6_k_f16_xmx_slm*` so `Q6_K` output heads and weights accelerate alongside `Q4_0`/`Q4_1`/`Q5_K`/`Q8_0`.
- **GPU NextN MTP (`Qwen3.5`) & Single-Token Fused FFN**:
  - `mtp_run_qwen35` (`src/engine.c:1515-1589`) runs exclusively on CPU because `mf.kc_override` disables `gpu_pipeline_active` (`src/ops.c:166`) and does not invoke `ops_ffn_gate_up_quant` on `cn == 1`.
  - Enable `ops_ffn_gate_up_quant` for `cn == 1`, and allow `gpu_pipe` to target `mtp_kc`/`mtp_vc` USM buffers when `cn >= e->gpu_min_n` (MTP prompt prefill / multi-token accept).
- **Level Zero Host Argument & Command-List Caching**:
  - Each `run_chunk` layer currently calls `zeKernelSetArgumentValue` ~15–20 times per op (`src/gpu.c:598-615`, ~400–500 host calls per chunk).
  - Cache per-kernel invariant pointer/dimension arguments (or cache immutable per-shape `zeCommandListHandle_t` recordings keyed by `(chunk_n, kv_mode)`) to cut host CPU dispatch overhead on small `n=4..16` GPU batches.
- **GPU & SIMD Acceleration for LFM3-VL Vision (`mmproj`)**:
  - `src/vision.c:899-1147` executes all ViT patch GEMMs, scalar `expf`/`erff`/`powf`, 2D RoPE, and $O(N^2)$ attention (`vis_attn_job`) on CPU.
  - Add SIMD vectorization (`exp256_ps` / `gelu` / precomputed 2D RoPE tables) for CPU vision, and optionally pack `mmproj` weights into USM buffers so patch GEMMs and FlashAttention run on XMX GPU (~5–10× faster image prefill).

---

## 6. Phased Rollout & Verification

Develop each workstream on an independent feature branch (never directly on `main`) before merging:

1. **Branch `opt/act-f16-tiles-swizzle`**: `--act-f16` `slm8`/`16`/`32` tiles, tuned 2D L2 swizzling (`G=4/8`), and `Q4_1`/`Q5_K` fused `gate+up+act -> f16`.
2. **Branch `opt/qwen-gdn-cpu-fusion`**: Qwen3.5 `n=1` GDN prep reuse + fused `hv`-sharded conv/L2/recurrence/norm-gate kernel.
3. **Branch `opt/cpu-attn-barriers`**: Register-resident `attn_chunk_tile_tg1`, cached RoPE `(cs, sn)`, and fused reduce/postnorm barriers.
4. **Branch `feat/kv-q8`**: Optional `--kv-q8` / `--no-kv-q8` KV cache path across CPU Flash-Decoding and GPU FlashAttention.
5. **Branch `opt/q6k-mtp-vision`**: `Q6_K` repacking, `mtp_run_qwen35` fused FFN / GPU path, Level Zero arg caching, and vision SIMD/GPU offload.

**Merge Gate per Branch**:
- `make check` and `make check-asan` pass with zero failures.
- `tools/bench_compare.py` demonstrates verified `pp` / `tg` gains against baseline on `LFM3-1.7B`, `Qwen3.5-9B`, and `gemma-4-12B`.
- `tools/verify_sycl_oracle.py` passes `6/6` short + medium checks (`README.md` updated accordingly).
