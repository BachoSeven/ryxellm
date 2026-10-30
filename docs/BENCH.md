# Mini benchmarks

Run date: 2026-10-30. Reproduce: `make bench` (generates `build/synth-full.gguf` if missing).

**Read this first.** These numbers come from a cloud sandbox, not your laptop, and from a model with
**random weights in the real LFM3-1.7B-QAD-Q4_0 layout** (993.1 MiB, same tensor names/shapes/types as your
dump). Throughput depends on shapes and quantization, not on weight values, so the relative picture is
meaningful; the absolute numbers are not predictions for your machine. No llama.cpp comparison was possible
(not allowed here), so there is no "faster than X" claim.

| | |
|---|---|
| CPU | Intel Xeon @ 2.10 GHz, **2 vCPUs** (virtualized), AVX2 + AVX-VNNI + AVX512-VNNI (kernels use 256-bit VNNI) |
| RAM | 8 GB, L2 4 MiB, L3 260 MiB (shared) |
| Build | gcc 13.3, `-O3 -march=native -ffp-contract=off` |
| Method | median of 3; prefill = one batch; decode = single tokens from a session; "depth" = KV pre-filled with synthetic data so attention cost at depth can be measured without prefilling |

## End to end (full-size synthetic model)

| threads | depth | prefill pp128 (tok/s) | decode tg32 (tok/s) |
|---:|---:|---:|---:|
| 2 | 0 | 21.3 | 10.5 |
| 2 | 1024 | 21.6 | 10.3 |
| 2 | 4096 | 15.8 | 8.3 |
| 1 | 0 | 12.5 (pp64) | 5.9 |
| 1 | 4096 | 8.7 (pp64) | 4.6 |

Kernel choice (2 threads, depth 0): VNNI 10.5, AVX2 10.8 tok/s decode (same within noise), scalar reference 2.25.

## What the micro-benchmarks say (`bench/bench_kernels.c`)

| measurement | result |
|---|---|
| Raw read bandwidth (512 MiB, 256-bit loads) | 11.5 GB/s per thread, 27 GB/s with 2 threads |
| Q4_0 dot, one 2048-wide row, L1-resident | ~100-120 ns/row, ~17-21 GMAC/s per thread |
| Q4_0 matvec streaming 110 MB, 1-row kernel | 3.2 GB/s per thread |
| same, 4-row kernel | 4.0 GB/s per thread |
| same, 4-row + software prefetch (adopted) | 5.4 GB/s per thread, 9.7 GB/s with 2 threads |
| Q6_K head, float dequant + dot (first version) | 2.3-2.7 us/row -> ~300-350 ms per token single-thread |
| Q6_K x Q8_K integer kernel (adopted) | decode went 3.7 -> 9.8 tok/s end to end |
| fork-join barrier | ~0.2-1.2 us (2 threads) |

## Reading the results

* **Decode (10.5 tok/s)** moves ~1.04 GB of weights per token, i.e. ~10.9 GB/s effective. That is the same as the
  streaming Q4_0 kernel (9.7 GB/s) and well under the 27 GB/s the memory system can deliver, so decode is limited by
  **kernel efficiency**, not DRAM. Honest ceiling if the kernels reached the raw bandwidth: ~25 tok/s here.
* **Prefill (21 tok/s)** is ~1.47 GMAC/token (the head runs once per batch, not per token) x 21 = ~31 GMAC/s
  = ~16 GMAC/s per thread, close to the L1-resident kernel rate (17-21): compute bound on nibble unpacking. Each (row, token) pair currently re-decodes the 4-bit weights.
* **Depth.** At 4096 context decode drops 21% (10.5 -> 8.3): attention reads ~100 MB of f32 KV per token across
  the 6 global layers (the 5 SWA layers read only 256 keys). f16 KV would halve this.
* **Barrier cost is negligible** (~1 us x ~100 regions per token = ~0.1 ms of ~95 ms).
* **Head.** The 128000 x 2048 Q6_K head is 215 MB, ~20% of all weight bytes per decoded token.

## Where the next speed would come from (not done)

1. Repack Q4_0 weights at load into 4-row interleaved tiles so each block is unpacked once per 4 rows and the stream
   is contiguous (the usual "Q4_0_4x8" idea): expected to help both decode streaming and prefill.
2. A row x 4-token prefill micro-kernel that decodes each weight block once for four tokens.
3. 512-bit VNNI on CPUs that have it (this sandbox does; Raptor Lake, the CPU Xenolith targets, has only 256-bit AVX-VNNI).
4. f16 KV and an SWA ring.
5. GPU prefill (the Xenolith idea) only if the CPU prefill, after 1-3, is still far from what the iGPU offers.
   That decision needs numbers from the target laptop, which this sandbox cannot provide.
