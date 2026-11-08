# Benchmarks & Performance Analysis

Target hardware: **Intel Core Ultra 7 155H** (Meteor Lake, 6P + 8E + 2LPE cores, AVX-VNNI) with integrated **Intel Arc Graphics** (8 Xe-cores / 128 XMX systolic engines, shared LPDDR5x memory).
Model: **LFM3-1.7B / LFM3-VL-2B text backbone** (`Q4_0` body + `Q6_K` tied embedding/head, 993.1 MiB, 24 layers: 13 ShortConv + 5 SWA + 6 Global GQA).

Reproduce:
```sh
./bin/lfmolith bench <MODEL.gguf> --batch 512 --pp 512 --tg 128 --depth 0 --reps 3
./bench/compare_sycl.sh <MODEL.gguf> <LLAMA_BIN_DIR>
./tools/plot_tps.py --model <MODEL.gguf> --example all --compare
```

---

## 1. Short-Context Comparison (`depth = 0`)

| Engine / Backend | `pp128` (tok/s) | `pp512` (tok/s) | `tg32` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---:|---:|
| **`lfmolith` (Hybrid GPU + CPU, default)** | **1,246** | **1,778** | **52.9** | **52.7** |
| `llama.cpp` SYCL (Intel oneAPI iGPU) | 1,073 | 1,226 | 35.1 | 35.2 |
| `lfmolith` Speedup vs `llama.cpp` SYCL | **+16.1%** | **+45.0%** | **+50.7%** | **+49.7%** |

---

## 2. Long-Context Scaling (`depth = 0 .. 16384`)

Measured with `LFM3-VL-2B-QAD-Q4_0.gguf` (`--batch 512 --kv-f16`):

| Context Depth | `aa7fb7d` Tiled FlashAttn (`pp512` tok/s) | `daa0e4f` Prev GPU (`pp512` tok/s) | `ee35061` Legacy GPU (`pp512` tok/s) | Decode (`tg` tok/s) |
|---:|---:|---:|---:|---:|
| `0` | **1,778** | 1,778 | 510 | **52.9** |
| `2,048` | **1,508** | 796 | 428 | **49.5** |
| `4,096` | **1,341** | 491 | 350 | **46.2** |
| `8,192` | **1,088** | 275 | 248 | **40.5** |
| `14,336` | **884** | 145 | 142 | **34.8** |
| `16,384` | **874** | 143 | 140 | **33.4** |

See [`docs/tps/`](tps/) for full telemetry CSV traces and comparison plots:
- [`tps_plot_aa7fb7d.png`](tps/tps_plot_aa7fb7d.png)
- [`tps_plot_comparison_think.png`](tps/tps_plot_comparison_think.png) (`16K` long-reasoning trace)
- [`tps_plot_comparison_agentic.png`](tps/tps_plot_comparison_agentic.png) (`30-turn` multi-turn agentic trace)

---

## 3. Key Architectural Optimizations

1. **Double-Buffered SLM FP16 Systolic (`dpas`) GEMMs (`src/gpu.cl`)**:
   - Repacks `Q4_0` weights at load time into VNNI-interleaved 4-bit tiles (`fp16_b`) stored in Level Zero device memory (`src/model.c`).
   - Uses `-cl-intel-256-GRF-per-thread` (`gemm_q4_xmx_slm64` and `gemm_q4_fused_gate_up_silu_xmx_slm64`) with double-buffered Shared Local Memory (`SLM`) staging to hide global memory latency and drive Intel Xe-core XMX `intel_sub_group_f16_f16_matrix_mad_k16` instructions.
   - Fuses `ffn_gate + ffn_up + SiLU` into a single systolic kernel pass, cutting FFN prefill bandwidth and dispatch overhead in half.
2. **32-Query/WG GQA Tiled FlashAttention (`src/gpu.cl`)**:
   - Packs `4` GQA query heads (`4:1` ratio) $\times$ `8` query positions = `32` queries per workgroup (`256` threads = `8` threads/query across `head_dim=128`).
   - Prefetches `16` FP16 K and V vectors into double-buffered SLM (`8 KiB`) per barrier and computes `4` keys per inner loop iteration via branchless 4-key block online softmax, delivering a **3.96×–6.0×** prefill speedup at 8K–16K context.
3. **Zero-Copy Hybrid CPU+iGPU Pipeline (`src/engine.c`, `src/ops.c`)**:
   - Prefill (`n > 1`) executes end-to-end on the Intel Arc iGPU with zero per-op host barrier stalls, writing directly into Shared USM FP16 KV caches (`4096`-byte page aligned to avoid CPU L1D/L2 set aliasing across layers).
   - Single-token decode (`n == 1`) runs on the CPU via 4-row interleaved AVX-VNNI `Q4_0×Q8_0` / `Q6_K×Q8_K` kernels and F16C KV attention without PCIe copy overhead.
