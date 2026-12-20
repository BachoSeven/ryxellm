# Research Log

Why `xellm` is built the way it is. **Part 1** states project intent and merge bars. **Part 2** holds durable hardware evidence and dead ends, each with its numbers and *what would reopen it*. **Part 3** is the append-only **Decisions Log**: read it before reversing a documented choice or retrying a dead end, and append new entries rather than editing history.

**Shared terms**
- **Reference laptop**: Intel Core Ultra 7 255H (Arrow Lake-H: 6 P-cores w/ 3 MiB L2 each + 8 E-cores in two 4 MiB L2 clusters + 2 L3-less LP-E cores, 24 MiB L3, AVX2 / AVX-VNNI) + Intel Arc 140T iGPU (`0x7d51`, 8 Xe2 cores / 128 XVEs, XMX DPAS, 8 MiB L2, shared LPDDR5X).
- **`pp` / `tg`**: Prompt processing (prefill, compute-bound) and token generation (decode, DRAM-bandwidth-bound).
- **USM**: Level Zero Unified Shared Memory (`zeMemAllocHost`, Host-Cached, zero-copy between CPU and Arc iGPU).
- **MTP / DSpark**: Speculative drafting via embedded `NextN` / companion assistant heads (`--mtp`) or DSpark drafters (`--dspark`).
- **Oracle**: Reference check against exact CPU FP32 math (`tests/test_reference.c`, `test_quant`, `test_qwen4`) or `llama.cpp` SYCL (`tools/verify_sycl_oracle.py`).

---

## Part 1: Intent

- **Standalone C11 + Level Zero.** Zero framework dependencies (`llama.cpp`, SYCL, Python runtime). Minimal system libs (`libc`, `libm`, `pthreads`, `libdl`, `libreadline`, `libpng`, optional `libze_loader` + `ocloc`), always compiling cleanly with `GPU=0`.
- **Hybrid execution over shared memory.** Prefill and vision run on Arc XMX iGPUs; low-latency decode runs on CPU AVX-VNNI/AVX2 over zero-copy USM. Neither path is allowed to break the other's numerical parity.
- **Exactness before clever shortcuts.** Defaults favor numerical parity with reference FP32 / `llama.cpp` (`--act-f16` default over `--act-q8`). Faster lossy or experimental paths stay opt-in until parity and net wins are proven.
- **Ceilings before tuning.** Every optimization starts from DRAM-BW (`tg`) or TFLOP/s (`pp`) rooflines and `--profile` phase shares, never guesses.
- **Low complexity.** Keep non-test `src/` LoC compact; prefer declarative tables, tagged-union ADTs, and template codegen over duplicated ladders.
- **Docs for a fresh reader.** Write project rules and facts without quoting chat sessions; keep `README.md` user-facing and put internal rationales here.

---

## Part 2: Evidence & Dead Ends

### Measured Hardware Facts (Reference Laptop)
- **Roofline ceilings** *(2026-12-09)*: CPU sustained read bandwidth `75–102 GB/s` (thermal/model dependent); Arc 140T XMX `~4.9 TFLOP/s` (FP16) and `~6.8–7.0 TFLOP/s` (INT8 DPAS). *Reopens on new CPU/iGPU generation.*
- **No direct GPU access to `mmap`** *(2026-12-11)*: `zeDeviceGetMemoryAccessProperties` reports `sharedSystemAllocCapabilities = 0`. GPU kernels can only read `zeMemAllocHost` USM allocations, not arbitrary `mmap`'d GGUF weights. *Reopens when Intel Level Zero driver + kernel enable shared system allocations.*
- **USM 4 KiB TLB tax** *(2026-11-28)*: `zeMemAllocHost` lacks THP (4 KiB pages), costing CPU-only loops extra TLB misses on multi-GB slabs (e.g., Bonsai CPU MTP `-13.4%` in `auto` vs `--no-gpu`). *Reopens if Level Zero adds 2 MiB USM huge-page backing.*
- **Source GGUF `MADV_DONTNEED`** *(2026-11-22)*: Advising `MADV_DONTNEED` on repacked 2D weight ranges in the source `mmap` (excluding `token_embd.weight`) immediately reclaims duplicate clean RSS while remaining safe if fallback paths fault pages back in.
- **Xe2 XMX kernel rules** *(2026-11-18)*: Uniform `intel_sub_group_block_read8` over contiguous `vstore8` SLM tiles eliminates scattered gathers (`+15%` GEMM, `1.6×–2.1×` `D=256/512` FlashAttention); post-K-loop SLM reuse for fused `block_q8` output eliminates FP32 intermediates; `fused_add_rmsnorm_q8` removes ~95 launches/pass on 48L models; small-batch verify (`n=4..8`) requires 128-GRF `slm8` kernels (100% EU occupancy) rather than 256-GRF `slm64`.

### Dead Ends
- **Scheduling LP-E cores in default thread pool** *(2026-11-15)*: Running 16 unpinned threads across 6P + 8E + 2 LP-E cores collapsed `LFM3-1.7B` decode `-44%` (`60+ → 33.9 tok/s`) from barrier stragglers. *Reopens only on homogeneous CPUs or asymmetric work-stealing without per-layer barriers.*
- **Pre-DPAS register dequant (`Q4_0 -> FP16`) for peak prefill** *(2026-11-18)*: `gemm_q4_f16_xmx_slm64` hit `3.3–3.5 TFLOP/s` (`0.50×` of INT8 `6.8–7.0 TFLOP/s`) due to 2:1 INT8:FP16 DPAS throughput and `32 KiB` vs `18 KiB` SLM halving EU occupancy. *Reopens on Xe hardware with 1:1 FP16:INT8 DPAS or larger SLM.*
- **Unconditional 2D L2 workgroup swizzling** *(2026-11-18)*: Swizzling helped `K >= 6144` (`1.41×` at `n=1024`), but hurt weight reuse for `K <= 4096` where activations already fit in the `8 MiB` GPU L2. *Reopens only for iGPUs with much smaller L2.*
- **Intra-matmul CPU + GPU work splitting** *(2026-11-20)*: Splitting a single `ops_mm` row range across CPU and iGPU suffered LPDDR5X row-buffer contention and lost to whole-batch single-device dispatch. *Reopens on dual-pool discrete+integrated memory.*
- **Opt-in Gemma-4 GPU head & fused CPU assistant FFN** *(2026-11-21)*: `--gpu-head` regressed Gemma-4 12B TG1024 (`17.47 → 16.95 tok/s`); `XELLM_MTP_FUSED_FFN=1` regressed TG1024 (`23.15 → 21.39 tok/s`). *Reopens if a single-launch fused GPU verify+head path eliminates host round-trips.*
- **Bonsai 2.5 27B isolated MTP-projection tuning** *(2026-11-29)*: Exact-projection tweaks yielded no E2E TG512 gain (`24.65 → 24.38 tok/s`) because `--profile` attributes `82.6%` of decode time to target verification (`48.9%` to target FFN). *Reopens only after target-FFN bandwidth is cut substantially.*
- **`_MM_HINT_NTA` prefetch on Qwen4 MoE weights** *(2026-12-10)*: Replacing `_MM_HINT_T0` with `_MM_HINT_NTA` in `dot4_iq4_xs_q8` / `dot4_q4_K_q8` regressed Qwen4 `tg128` (`22.23 → 22.04 tok/s`). *Reopens on CPUs with different LLC allocation policies.*
- **GPU `n=1` decode (`--gpu-tg`) for unstaged `mmap` MoE models** *(2026-12-11)*: Subgroup-reduction `gemv.cl` on Qwen4 dropped warm `tg128` `21.28 → 8.30 tok/s` (`0.39×`) due to `~510 MB/tok` CPU→USM staging (`sharedSystemAllocCapabilities = 0`), with only `1 °C` cooler steady-state temp (`65 → 64 °C`), and `--gpu-tg --gpu-head` hit `6.03 tok/s` / `97 °C`. *Reopens if `sharedSystemAllocCapabilities` becomes non-zero or expert weights fit resident in USM.*

---

## Part 3: Decisions Log (Append-Only)

- **2026-11-18: Gate 2D L2 workgroup swizzling to `n_tok >= 512 && K >= 6144`.** Recovers `1.41×` on large `ffn_down` without hurting L2-resident `K <= 4096` GEMMs. *Reopens if GPU L2 size changes materially.*
- **2026-11-20: Default CPU pool to `n_pcores + n_e_l2_clusters` (`6P + 2E = 8`) with round-robin L2-cluster pinning, excluding LP-E cores.** Beats 14T by `+6.3%` on Gemma-4 12B while keeping battery package temp at `54 → 58 °C` and matching 14T on `LFM3-1.7B`. *Reopens on non-hybrid or many-cluster CPUs.*
- **2026-11-20: Route whole batches `n >= gpu_min_n` to GPU with 128-GRF `slm8` kernels instead of splitting single matmuls.** Lifted Gemma-4 12B MTP `tg1024` from `16.07 → 18.79 tok/s` (`23.84 tok/s` with `fused_add_rmsnorm_q8` + `6P+2E`). *Reopens if discrete VRAM separates CPU/GPU memory buses.*
- **2026-11-21: Keep `--gpu-head` and `XELLM_MTP_FUSED_FFN` opt-in (default off).** Both regressed Gemma-4 TG1024 (`-3%` / `-7.6%`). *Reopens with a verified median win across >= 3 alternating runs.*
- **2026-11-22: Default prefill activations to `--act-f16` (on-the-fly weight dequant), keeping `--act-q8` opt-in.** Matches `llama.cpp` numerical precision with zero extra `fp16_b_buf` memory and faster `pp16`; users wanting peak `pp1024` opt into `--act-q8`. *Reopens if an INT8 path matches FP16 perplexity across all supported models.*
- **2026-12-11: Keep `--gpu-tg` opt-in (default off).** Warm `tg128` on Qwen4 is `0.39×` CPU due to per-token USM staging, though peak temp drops `84 → 71 °C`. *Reopens when Level Zero supports direct host-mmap reads (`sharedSystemAllocCapabilities != 0`).*
- **2026-12-17: Enforce strict one-way module DAG (`cli` root, `ui` independent of `cli`, `agent` independent of `models`, `core` independent of `models` via `core/model_spec.h`, `gpu` narrowed to leaf `quant.h`/`gguf.h`).** Eliminates 3 of 4 top-level cycles and hidden `stb_ds` link coupling. *Reopens only if a subsystem split requires a new core extension interface.*
- **2026-12-19 — Track build settings and split runtime responsibilities.** A CPU build followed by `GPU=1` previously retained the CPU binary. Configuration stamps and compiler dependency files now rebuild affected objects. A clean parallel GPU → CPU → GPU sequence linked the expected loader in both GPU builds, and the three OpenCL outputs required one generator invocation. GPU builds require GNU Make 4.3 for grouped targets. CLI validation, diagnostics and private interfaces brought non-vendored C and header lines from 50,132 to 50,358. The cache hash covers all split cache sources, so existing prefixes need repopulation. Revisit the build layout if simultaneous configurations must coexist or older Make versions become a target.
- **2026-12-19 — Store the disk cache limit in the version 4 directory index.** Omitting `--kv-cache-max` previously reset the limit to 1 GiB. Separate processes reused a 2 GiB setting and retained a later 64 MiB limit across a cache clear. Node payloads remain at version 3. Revisit if models sharing a directory need independent limits.
- **2026-12-19 — Keep Hub resolution in the CLI and verify before publishing.** Optional OpenSSL handles HTTPS and SHA-256. The default catalog pins 11 variants in nine repositories. All 11 passed planning on 16 MiB shard prefixes. A two-file resume fetched the last 2 MiB of each file and produced matching local and cached greedy output. Revisit the 32 MiB metadata cap if a compatible export needs more, and the two-worker limit after measuring cold transfers.
- **2026-12-20 — Use picohttpparser for Hub HTTP response framing.** Delegating header parsing and chunk decoding reduced `src/hf/http.c` from 856 to 792 lines. The two vendored files add 811 lines and the GPU-enabled CLI grew by 4,456 bytes. OpenSSL still handles TLS. A fragmented TLS fixture and live range resume passed. Revisit if the 256-field bound rejects legitimate Hub responses or if maintaining the remaining transport outweighs the cost of a full HTTP dependency.
- **2026-12-20 — Gate GGUF `MADV_WILLNEED` by RAM headroom and exclude `per_layer_token_embd.weight`.** Calling shard-wide `MADV_WILLNEED` with only 2 GiB headroom before allocating repacked slabs and engine buffers caused Qwen4-35B-A3B (`29.4 GiB` on `30.8 GiB` host) to swap out `xellm`'s own heap (`VmSwap=273 MiB`, `RssAnon=6.6 MiB`, `44.5 GB` SSD reads, `<10 tok/s`) versus `VmSwap=0`, `RssAnon=280 MiB` after restart. `MADV_WILLNEED` now runs after slab allocation only when `non_ple_gguf + repack_bytes + fp16_b_bytes + 4 GiB <= MemAvailable`, skipping PLE; `token_embd.weight` is advised `MADV_RANDOM` after repacking, while mmap'd MoE experts keep default `MADV_NORMAL` readahead (~544 KiB sequential per expert). *Reopens if cold-start benchmarks on mid-size models show slower first-turn prefill.*
