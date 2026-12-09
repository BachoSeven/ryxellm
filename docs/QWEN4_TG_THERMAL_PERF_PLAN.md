# Qwen4-35B-A3B TG Thermal & Lossless Performance Optimization Plan

Target hardware: Intel Arrow Lake laptop (hybrid P/E cores, AVX2/AVX-VNNI, Intel Arc 140T 128EU UMA iGPU, ~30 GiB LPDDR5x).
Target model: `models/unsloth-qwen4-35b-a3b-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (40 layers: 30 GDN + 10 QSA, 256E top-8 MoE + shared expert, `hc=4`, layer-1 PLE, embedded `blk.40` NextN MTP).

---

## 1. Baseline & Thermal Root Cause

### Measured Ceilings & Current Baseline (`354b0c0`)
- Machine ceilings (`bench/bench_ceilings.c`, `flock`, median of 7):
  - CPU Read BW: **`74.79 GB/s`**
  - GPU XMX Q8×F16: **`4.89 TFLOPS`**
  - Qwen4-35B-A3B-UD-IQ4_XS active read/token (`B=1`): **`2.659 GB/tok`** → theoretical ceiling **`28.13 tok/s`** (`33.81 tok/s` for `B=2` MTP @ 70% acc).
- Current `tg256` server baseline (`-t 8 --ctx 1024 --no-think --temp 0`):
  - `lfmolith` (no-MTP): **`23.09 tok/s`** (`82.1%` of ceiling)
  - `lfmolith (MTP)`: **`22.71 tok/s`**
  - `llama-sycl`: **`12.53 tok/s`** (slower, but runs cool and barely spins up fans during TG)
  - `llama-vulkan`: **`10.90 tok/s`**

### Why `lfmolith` Runs Much Hotter Than `llama-sycl` During TG
1. **CPU AVX2/VNNI Turbo vs Low-Voltage iGPU Streaming**:
   - `B=1` TG is **100% memory-bandwidth bound** (`2.659 GB/tok` on a ~75 GB/s bus), not compute-bound.
   - Because `default_gpu_min_n` for `ARCH_QWEN4EXP` is `48` (`src/engine.c:202`, `src/arch_profile.c`), `B=1` TG runs entirely on **8 CPU cores** executing AVX2/VNNI dot products at high-voltage turbo (~35–55 W package power).
   - `llama-sycl` offloads TG matvecs to the Arc 140T iGPU, which runs bandwidth-bound at low voltage/clock (~12–18 W) while CPU cores remain in deep C-states. (`llama-sycl` only gets `12.53 tok/s` because SYCL launch overhead and uncoalesced kernels pull ~33 GB/s instead of ~60–70 GB/s — not because the iGPU lacks DRAM bandwidth.)
2. **Busy-Spin Pool Barriers**:
   - `WORKER_SPIN_ITERS = 250000` (`src/pool.c:168`, ~2.5 ms busy-spin in `_mm_pause()`) keeps all 7 worker threads in C0 active state across ~250 `pool_run` barriers per token and during non-parallel gaps (`ops_q4_ple`, norms, sampling).

---

## 2. Measurement, Telemetry & Verification Protocol

**Hard constraints (all tracks must satisfy):**
- **Lossless**: `--temp 0` greedy token output on `"The capital of France is"` (`-n 64`) and `tests/test_qwen4` must match baseline bit-for-bit (or within existing FP16/GPU tolerance for GPU kernels, with 16/16+ greedy token parity verified against CPU).
- **Serialized benchmarks**: Always wrap benchmarks and microbenchmarks in `flock /tmp/lfmolith-bench.lock`.
- **Full regression suite**: Run `make clean && make -j && make check` (0 warnings, 0 failures).
- **Separate feature branch**: Work on a dedicated branch (e.g. `perf/qwen4-tg-thermal`) and commit each verified milestone.

### Telemetry to Record for Every Experiment
Record both **speed** and **thermal/efficiency** metrics over a sustained 60-second or `tg256` run (wait for idle temp to settle between runs, or alternate A/B/A/B):
- **Throughput & per-bucket profile**:
  ```bash
  LFMX_PROFILE=1 flock /tmp/lfmolith-bench.lock ./bin/lfmolith run \
    models/unsloth-qwen4-35b-a3b-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    -p "Explain how a CPU cache works in detail." -n 128 --temp 0 --no-spec -t 8
  ```
- **Thermal & frequency sampling** (non-root readable; note `/sys/class/powercap/intel-rapl:0/energy_uj` is `root`-only on this host):
  - Sample every 0.5s during the run:
    - Package/CPU temps: `/sys/class/thermal/thermal_zone*/{type,temp}` (specifically `x86_pkg_temp`, `TCPU`, `SEN*`) and `/sys/class/hwmon/hwmon*/temp*_input`.
    - Fan RPM (if exposed): `/sys/class/hwmon/hwmon*/fan*_input`.
    - CPU/iGPU clocks: `/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq` and `/sys/class/drm/card*/gt_cur_freq_mhz` (or `gt/gt0/rps_cur_freq_mhz`).
  - Report: **mean `tok/s`**, **peak & steady-state `x86_pkg_temp` (°C)**, **ΔT above idle**, and **fan RPM** (if present).

---

## 3. Track 1 — Dedicated Lossless GPU `n=1` GEMV Offload (Highest Thermal + Perf/Watt Impact)

### Motivation
Current GPU kernels in `src/gpu.c` use XMX DPAS tiles (`slm8`/`16`/`32`/`64`), which waste 87.5% of compute/registers at `n=1`, forcing `n < 48` onto the CPU. Dedicated **subgroup-reduction GEMV** kernels (`n=1` and `n=2` for MTP) eliminate XMX padding, saturate UMA LPDDR5x bandwidth at ~12–18 W, and let CPU worker threads sleep in C-states (`WORKER_GPU_SPIN_ITERS`).

### Target Kernels (ordered by TG time share)
1. **Routed MoE experts (`moe_exps`, ~55–60% of TG time)**:
   - Formats: `iq4_nl` (repacked from `GT_IQ4_XS`) and `q4_1` (repacked from `GT_Q4_K`), already resident/mappable in USM via existing `lfm_gpu` weight helpers.
   - Kernel 1a: `gemv_iq4_nl_f16_grouped_gu_silu` & `gemv_q4_1_f16_grouped_gu_silu`
     - Dispatch all `K=8` selected experts in **1 Level Zero launch** (workgroup grid: `(ceil(FF / rows_per_wg), K=8)`).
     - Each subgroup (`sg_size = 16`, `__attribute__((intel_reqd_sub_group_size(16)))`) computes 1 (or 2) output rows of **both** `gate` and `up` simultaneously (sharing the same `x_f16` vector in SLM/L1), reduces with `sub_group_reduce_add`, applies `silu(g) * u`, and writes `act_f16[k * FF + r]` directly in USM.
     - Use coalesced `uint4` / `ushort4` loads along `K_dim` and keep the `iq4_nl` 16-entry LUT in **SLM** (`__local half lut[16]`).
     - **DO NOT** use `intel_sub_group_shuffle` for the `iq4_nl` LUT (previously benchmarked as a 35% regression: `302 → 198 tok/s`).
   - Kernel 1b: `gemv_iq4_nl_f16_grouped_down_acc` & `gemv_q4_1_f16_grouped_down_acc`
     - Single launch across `E` output rows: loops over the `K=8` selected experts in exact `k=0..7` order (or reduces per-expert then weighted-sums `w[k] * out[k]` in exact `k=0..7` order for deterministic greedy parity) and writes directly to `block_out` in USM.
   - Also fold `shexp` (`ffn_gate_shexp` / `ffn_up_shexp` / `ffn_down_shexp`, `src/ops.c:4867`) onto GPU GEMV right after (or in the same command list before sync!).
2. **LM Head (`output_qm`, `GT_Q6_K`, ~13% of TG time, `~5.8 ms/tok`)**:
   - Kernel 2: `gemv_q6_k_f16` (`248,320 × 2048`).
   - Subgroup-16 reduction per output row; reads repacked `q6_K` blocks coalesced from USM, writes FP32 logits directly to host-visible USM `logits` buffer.
   - Huge win for both no-MTP (`n=1`) and MTP (`n=2` verify + `blk.40` draft head!).
3. **Dense GDN / QSA Projections (optional phase 1c once 1a+2 win)**:
   - `gemv_q4_1_f16` / `gemv_iq4_nl_f16` / `gemv_bf16_f16` for `qkv`/`z`/`o` projections when `n=1`, keeping `cur` in USM across layers to avoid host-device round-trips.

### Integration & CLI Controls
- **Files**:
  - `src/gpu.c` / `src/gpu.h`: OpenCL C kernels, `zeKernelCreate` handles, `lfm_gpu_q4_moe_gemv(...)`, `lfm_gpu_gemv_q6_k_f16(...)`.
  - `src/ops.c`: dispatch `ops_q4_moe_ex` (`src/ops.c:4883`) and `ops_head` (`src/ops.c:1160`/`1224`) to GPU GEMV when `n <= 2` and GPU TG is enabled.
  - `src/engine.c`, `src/cli_opts.h`, `src/main.c`: add symmetric `--gpu-tg` / `--no-gpu-tg` (and `LFMX_GPU_TG=auto|0|1`, default `auto` once verified faster/cooler, or `0` while experimental).
  - `src/pool.c`: ensure `pool_set_spin(pool, 0)` (i.e. `WORKER_GPU_SPIN_ITERS = 2500`) is active whenever GPU TG runs so CPU workers sleep instead of spinning while waiting on `zeCommandQueueSynchronize`!
- **Unit tests**:
  - `tests/test_quant.c`: test `gemv_iq4_nl_f16`, `gemv_q4_1_f16`, `gemv_q6_k_f16` at `n=1` and `n=2` against CPU reference (`max_diff` / `rel_rms` thresholds).
  - `tests/test_qwen4.c`: verify GPU TG `n=1` vs CPU `n=1` logit parity (`rel_rms`, argmax match).
- **Expected Outcome**:
  - **Thermals**: `x86_pkg_temp` drop of **15–25 °C** (matching `llama-sycl`'s quiet fan profile) as CPU cores drop out of AVX2 turbo into C-states.
  - **Speed**: target **20–25+ tok/s** (1.6–2.0× faster than `llama-sycl` `12.53 tok/s` at similar low wattage).

---

## 4. Track 2 — CPU Thread-Count, Core-Type & Spin-Wait Tuning (Low-Effort Thermal Win)

### Motivation
Even on pure CPU TG (`--no-gpu-tg` or fallback ops), Arrow Lake's LPDDR5x memory controller saturates well before 8 AVX2 P+E cores at 5 GHz. Running fewer threads or reducing busy-spin cuts package wattage dramatically with minimal (or zero) tok/s loss.

### Concrete Experiments & Changes
1. **Configurable Spin-Wait (`src/pool.c`)**:
   - Currently `WORKER_SPIN_ITERS = 250000` (`src/pool.c:168`) is compile-time fixed.
   - Add env override `LFMX_SPIN_ITERS` (and/or `--spin` / adaptive decay: e.g., spin 2000–20000 iters, then `futex_wait`).
   - Measure `LFMX_SPIN_ITERS` ∈ `{0, 2000, 10000, 50000, 250000}` on Qwen4 TG (`tok/s` + `x86_pkg_temp`).
   - Also check `pool_set_spin(pool, 0)` during single-threaded CPU phases (`ops_q4_ple`, sampling) or GPU waits.
2. **Thread-Count & Core-Type Sweep (`src/pool.c`, `bench/`)**:
   - Benchmark Qwen4 `tg256` at `-t 4`, `-t 5`, `-t 6`, `-t 8` (and compare `--pin` vs `--no-pin`).
   - Inspect `pool_discover_cpus` (`src/pool.c:158`): on hybrid Arrow Lake, test whether **E-core-only** or **P+E balanced** affinity at `-t 6` saturates ~70 GB/s at much lower voltage/temp than P-core AVX2 turbo!
   - If a lower default thread count or spin count gives ≥95% of peak `tok/s` with ≥10 °C lower steady-state temp, document it and consider exposing an optional `--power-mode` / `--quiet` or tuned default.
3. **Expected Outcome**:
   - Immediate **8–15 °C** thermal reduction on CPU TG with <5% tok/s tradeoff (and potentially **faster** sustained TG over long agentic runs by avoiding Arrow Lake PL2 → PL1 thermal throttling!).

---

## 5. Track 3 — Lossless CPU TG Speedups (`23.09 → ~25–26 tok/s`)

### Motivation
Even when running on CPU, cutting wasted barriers, L3 cache pollution, and redundant quantization both raises peak `tok/s` (closer to the `28.13 tok/s` ceiling) and reduces total Joules per token.

### Concrete Optimizations (A/B test each one individually!)
1. **3A — Fuse Shared Expert (`shexp`) into `ops_q4_moe_ex` (`src/ops.c:4972-5007`)**:
   - Currently per layer:
     1. `pool_run(q4_moe_gu_job)` (routed `K=8` experts)
     2. `pool_run(q4_moe_down_job)` (routed `K=8` experts)
     3. `mm_task ts1` (`ffn_gate_shexp` + `ffn_up_shexp`, another `pool_run`)
     4. `mm_task ts2` (`ffn_down_shexp`, another `pool_run`) + `shexp` sigmoid gate add.
   - That is **4 separate `pool_run` barriers per layer** (`160` barriers/tok) and re-quantizes `cur` separately for `shexp`!
   - Fix: reuse the already-quantized `x_q8` from routed MoE and execute `shexp` gate/up inside `q4_moe_gu_job` (as virtual expert slot `K`) and `shexp` down + sigmoid gate inside `q4_moe_down_job`!
   - Eliminates **80 barriers/token** and redundant `x` quantization; 100% lossless (preserve exact FP32 accumulation order).
2. **3B — Fuse `SiLU` + `Q8_K` Activation Quantization into `q4_moe_gu_job` (`src/ops.c:4447`)**:
   - Currently `q4_moe_gu_job` writes FP32 `act[k][FF]` and `q4_moe_down_job` reads/quantizes it again across a barrier.
   - Quantize each expert's 256-element `SiLU(g)*u` slice directly to `Q8_K` (or `Q8_0`) in L1 right inside `q4_moe_gu_job` so `q4_moe_down_job` reads pre-quantized `Q8` activations with zero extra pass.
3. **3C — Non-Temporal Streaming Prefetch (`_MM_HINT_NTA`) for MoE Weights (`src/quant.c`, `src/ops.c`)**:
   - Routed MoE weights (`17.45 GB` total, ~545 MB/tok) have zero temporal reuse within a token, yet standard loads evict hot `gdn` recurrent states (`60 MB` across 30 layers) and `x_q8` activations from L2/L3.
   - A/B test `_mm_prefetch(..., _MM_HINT_NTA)` (2–4 blocks ahead) in `dot2xN_iq4_xs_q8`, `dot2xN_q4_K_q8`, and `B=1` `q4_moe_gu_job` / `q4_moe_down_job`. Keep ONLY if `LFMX_PROFILE=1` shows a statistically significant win across median-of-5 runs.
4. **3D — Cut Remaining Per-Layer Barriers in `hc_mix` / `gdn` / `hc_combine` (`src/engine.c`, `src/ops.c`)**:
   - Profile with `LFMX_PROFILE=1` after 3A–3C; check `hc` and `gdn` ms/tok and merge any back-to-back lightweight elementwise `pool_run` calls that spend more time in barrier sync than compute at `B=1`.

---

## 6. Recommended Execution Order & Acceptance Criteria

1. **Step 1 (Quick Baseline & Track 2 Sweep — ~30 min)**:
   - Measure current baseline (`354b0c0` or current HEAD): `tg256` `tok/s`, `LFMX_PROFILE=1` breakdown, peak/steady `x86_pkg_temp`, and CPU/GPU freq.
   - Run Track 2 sweep (`-t 4/6/8`, `LFMX_SPIN_ITERS`). Commit `LFMX_SPIN_ITERS` + any verified default win.
2. **Step 2 (Track 3A–3C CPU Lossless Wins — ~1–2 hours)**:
   - Implement & A/B test 3A (`shexp` fusion), 3B (inline `Q8` quant), 3C (`_MM_HINT_NTA`). Keep only verified wins; discard regressions.
3. **Step 3 (Track 1 GPU `n=1` GEMV Offload — ~2–4 hours)**:
   - Implement & verify `gemv_q6_k_f16` (LM head) first as a clean warm-up (`tests/test_quant.c` + `LFMX_PROFILE=1` `head` bucket check).
   - Implement & verify `gemv_iq4_nl_f16_grouped_gu_silu` + `gemv_q4_1_f16_grouped_gu_silu` + `grouped_down_acc` for `moe_exps` + `shexp`.
   - Benchmark full `tg256` (`--gpu-tg` vs `--no-gpu-tg` vs `llama-sycl`) comparing **both `tok/s` AND steady-state `x86_pkg_temp` / fan noise**.
4. **Final Verification Before Merge**:
   - `make clean && make -j && make check` (0 warnings, 0 failures).
   - 16/16+ greedy token parity (`--temp 0`) between CPU TG, GPU TG, and `llama-sycl`.
   - Update `docs/bench/qwen4_35b_a3b_compare_tg*.png` (and `README.md` if merging to `main`).
