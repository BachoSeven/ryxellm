# Performance & Hardware Research

Empirical benchmarks and performance characteristics for **lfmolith** on modern hybrid x86-64 CPU architectures.

---

## 1. Environment & Test Platform

- **Processor**: Intel Core Ultra 7 255H (Meteor Lake, 16 logical cores)
  - 6 P-Cores (Performance)
  - 8 E-Cores (Efficient)
  - 2 LP E-Cores (Low Power Island on SoC tile)
- **Caches**: L1d 480 KiB, L1i 768 KiB, L2 28 MiB, L3 24 MiB
- **SIMD Kernel**: `AVX-VNNI` / `AVX2`
- **Model**: Full 1.7B parameter synthetic LFM3 architecture (`build/synth-full.gguf`, 287 tensors, 1.729B params, Q4_0 / Q8_0 weights)

---

## 2. Token Generation (TG) Scaling vs. Thread Count

Measured using `lfmolith bench --pp 0 --tg 64 --reps 3 build/synth-full.gguf` across thread counts (1 to 16), comparing unpinned vs. pinned (`--pin`) worker threads.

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

Measured using `lfmolith bench --pp 512 --tg 0 --reps 3 build/synth-full.gguf` across chunk sizes $B \in [32, 512]$ with 16 worker threads:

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
