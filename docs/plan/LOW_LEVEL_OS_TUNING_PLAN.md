# LOW_LEVEL_OS_TUNING_PLAN.md — Userspace Low-Level OS & Microkernel Tuning

Status: **plan only, not implemented.**

## Goal

Capture the practical performance wins of bare-metal engines (such as `llm.asm`) purely from **Linux userspace**—reducing TLB misses, scheduler/C-state jitter, SSD page-fault overhead, and inner-loop register spills—without kernel modules or losing portability.

---

## 1. 2 MiB Huge Pages (`MADV_HUGEPAGE` / `MAP_HUGETLB`)

- **Target:** Large anonymous repacked weight slabs (`src/core/model_repack.c`), USM shared slabs, and file-backed `mmap` shards (`src/core/gguf.c`).
- **Mechanism:** Call `madvise(ptr, len, MADV_HUGEPAGE)` on 2 MiB-aligned allocations (with optional opt-in `MAP_HUGETLB` when system hugepages are pre-reserved).
- **Expected impact:** Cuts dTLB misses during full-weight sweeps on large dense and MoE models (~1–3% TG/PP gain, ~5–10 LoC, zero ABI change).
- **Validation:** Measure `dTLB-load-misses` (`perf stat`) and median `tg256` on `Qwen4-35B-A3B` and `Bonsai-2.5-27B`.

## 2. Wakeup & C-State Jitter Control

- **Target:** Single-token CPU decode (`n=1`) between thread-pool barriers (`src/core/pool.c`) and across interactive turns.
- **Mechanism:**
  - Optional `/dev/cpu_dma_latency` hold (write `int32_t 0` while a generation turn is active, close on idle) when readable/writable, preventing deep C-state entry mid-turn without burning idle battery.
  - Optional `--rt` / `nice` / `SCHED_FIFO` hint for pinned worker threads when permitted.
- **Expected impact:** Tighter p95/p99 token latency and fewer random slow tokens on laptop power profiles.

## 3. `io_uring` + `O_DIRECT` for RAM-Constrained SSD Expert Streaming

- **Target:** Large MoE models (`Qwen4-35B-A3B`, `Inkling-2 Mini`) on 8–16 GB RAM laptops where file-backed `mmap` page faults thrash the OS page cache.
- **Mechanism:** Pair a bounded, auto-sized expert LRU cache with async `io_uring` (`O_DIRECT`) reads to prefetch next-layer experts and per-layer embeddings (PLE) directly from NVMe without contending on Linux page-cache locks.
- **Dependency note:** Can use raw `io_uring_setup` / `io_uring_enter` syscalls (~150 LoC) to stay dependency-minimal (`libc` only).

## 4. Targeted x86-64 Assembly Microkernels (Only Where GCC Spills)

- **Target:** Tightest CPU decode inner loops (`IQ4_XS`, `IQ4_NL`, `PTQ1_0`, `Q4_K` in `src/core/quant.c`) after auditing `objdump -d` for YMM register spills or suboptimal `vpdpbusd` / `vpmaddubsw` scheduling.
- **Mechanism:** Isolated `.S` or inline-asm hot loops behind the existing `quant.c` dispatch table, verified bit-exact against scalar FP32 / `test_quant` before benchmarking.
- **Expected impact:** 2–5% on compute-tight or register-pressured quants (only kept if measured above noise floor).

---

## Explicit Non-Goals

- **Linux kernel module (ring-0):** Does not increase LPDDR5X DRAM bandwidth or AVX-VNNI throughput; `kernel_fpu_begin()` disables preemption and hurts scheduling while adding severe maintenance and safety risk.
- **Bypassing Level Zero for raw `xe` DRM ioctls:** Only shaves a few microseconds off GPU submission overhead, negligible on `pp` chunks (>10 ms) and irrelevant for CPU `n=1` decode.
