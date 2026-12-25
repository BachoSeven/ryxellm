# Qwen4-35B-A3B TG Thermal & Lossless Performance Optimization Plan

Target hardware: Intel Arrow Lake laptop (hybrid P/E cores, AVX2/AVX-VNNI, Intel Arc 140T 128EU UMA iGPU, ~30 GiB LPDDR5x).
Target model: `models/unsloth-qwen4-35b-a3b-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (40 layers: 30 GDN + 10 QSA, 256E top-8 MoE + shared expert, `hc=4`, layer-1 PLE, embedded `blk.40` NextN MTP).

---

## 1. Baseline & Thermal Root Cause

### Measured Ceilings & Historical Server Baseline
- Machine ceilings (`bench/bench_ceilings.c`, `flock`, median of 7):
  - CPU Read BW: **`74.79 GB/s`**
  - GPU XMX Q8×F16: **`4.89 TFLOPS`**
  - Qwen4-35B-A3B-UD-IQ4_XS active read/token (`B=1`): **`2.659 GB/tok`** → theoretical ceiling **`28.13 tok/s`** (`33.81 tok/s` for `B=2` MTP @ 70% acc).
- Historical `tg256` server baseline (`-t 8 --ctx 1024 --no-think --temp 0`, `lfmolith` at `9ca8639`):
  - `lfmolith` (no-MTP): **`23.09 tok/s`** (`82.1%` of ceiling)
  - `lfmolith (MTP)`: **`22.71 tok/s`**
  - `llama-sycl`: **`12.53 tok/s`** (slower, but runs cool and barely spins up fans during TG)
  - `llama-vulkan`: **`10.90 tok/s`**

### Thermal Hypotheses

- The estimated `B=1` weight traffic is 2.659 GB/token. Qwen4's default GPU dispatch threshold is 48, so the CPU executes the `B=1` dot products with AVX2/VNNI. `llama-sycl` offloads its decode matvecs to the Arc 140T. The performance runs provide throughput and package temperature, with package power and DRAM traffic still to be measured.
- Idle CPU pool workers spin between jobs. The AC sweep below measures the effect of reducing the spin budget while keeping the thread count fixed.

---

## 2. Measurement, Telemetry & Verification Protocol

**Hard constraints (all tracks must satisfy):**
- **Lossless**: `--temp 0` greedy token output on `"The capital of France is"` (`-n 64`) and `tests/test_qwen4` must match baseline bit-for-bit (or within existing FP16/GPU tolerance for GPU kernels, with 16/16+ greedy token parity verified against CPU).
- **Serialized benchmarks**: Always wrap benchmarks and microbenchmarks in `flock /tmp/lfmolith-bench.lock`.
- **Full regression suite**: Run `make clean && make -j && make check` (0 warnings, 0 failures).
- **Separate feature branch**: Work on a dedicated branch (e.g. `perf/qwen4-tg-thermal`) and commit each verified milestone.

### Telemetry to Record for Every Experiment
Use `tg256` to screen throughput and run at least 60 seconds of decode for a sustained thermal comparison. Cool between runs and bracket each candidate with controls.
- **Throughput & per-bucket profile**:
  ```bash
  flock /tmp/lfmolith-bench.lock ./bin/lfmolith run \
    models/unsloth-qwen4-35b-a3b-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    -p "Explain how a CPU cache works in detail." -n 128 --temp 0 --no-spec --profile -t 8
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
   - The single-token prototype, `gemv_q6_k_q8`, uses the existing eight-row Q6_K repack and Q8 activations. It assigns one output row per subgroup lane and writes FP32 logits to host-visible USM.
   - See the [head-only GPU measurements](#head-only-gpu-measurements-2026-12-09) for the decode and parity results. MTP remains a separate experiment.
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
   - `38d1cec` adds `LFMX_SPIN_ITERS` with the existing CPU default of 250,000 iterations. GPU phases cap the budget at 2,500 iterations. Zero parks idle workers immediately in either mode.
   - Screen `LFMX_SPIN_ITERS` ∈ `{0, 2000, 10000, 50000, 250000}` on Qwen4 TG (`tok/s` + `x86_pkg_temp`).
   - Also check `pool_set_spin(pool, 0)` during single-threaded CPU phases (`ops_q4_ple`, sampling) or GPU waits.
2. **Thread-Count & Core-Type Sweep (`src/pool.c`, `bench/`)**:
   - Benchmark Qwen4 `tg256` at `-t 4`, `-t 5`, `-t 6`, `-t 8` (and compare `--pin` vs `--no-pin`).
   - Inspect `pool_discover_cpus` (`src/pool.c:158`): on hybrid Arrow Lake, test whether **E-core-only** or **P+E balanced** affinity at `-t 6` saturates ~70 GB/s at much lower voltage/temp than P-core AVX2 turbo!
   - If a lower default thread count or spin count gives ≥95% of peak `tok/s` with ≥10 °C lower steady-state temp, document it and consider exposing an optional `--power-mode` / `--quiet` or tuned default.
3. **Expected Outcome**:
   - Qualify a setting if it retains at least 95% of the neighboring controls' throughput and lowers sustained package temperature by at least 10 °C.

### AC measurements on `38d1cec` (2026-12-09)

Tests used the Arrow Lake laptop on AC in the `performance` profile. The CPU screening command was `lfmolith bench "$MODEL" --pp 0 --tg 256 --depth 128 --reps N --no-gpu`, with `-t` and pinning set per run. The benchmark feeds fixed token IDs and reports median throughput. The historical server figures use a generated text workload. Each candidate ran between controls, with cooldown before each process. Package temperature was sampled every 0.5 seconds. The late-window value is the median of the final 20 seconds. Fan RPM and package energy were unavailable.

At eight pinned threads, the 2,000–50,000-iteration budgets ran at 23.16–23.35 tok/s with late package temperatures of 74–75 °C. Their adjacent controls ran at 23.11–23.37 tok/s and 75 °C. Zero spin ran at 21.91 tok/s and 74 °C, with neighbors at 22.40 and 23.11 tok/s and 75 °C. The screen supports keeping the default spin budget for the thread and affinity sweep.

The thread screen kept the 250,000-iteration budget. The eight-thread pool pinned to six P-cores and two E-cores on this host. For the explicit six-thread masks, `taskset` restricted affinity and `--no-pin` let the scheduler place workers within that mask.

| CPU placement | TG (tok/s) | Late package (°C) | Peak package (°C) |
|---|---:|---:|---:|
| 8 pinned, controls | 22.88–24.25 | 74–82 | 87–92 |
| 4 pinned P-cores | 16.62 | 80 | 101 |
| 5 pinned P-cores | 19.89 | 84 | 91 |
| 6 pinned P-cores | 21.92 | 79 | 89 |
| 6 unpinned | 21.94 | 79 | 91 |
| 6 E-cores (`6,7,8,10,11,12`) | 14.62 | 76 | 83 |
| 3 P-cores + 3 E-cores (`0,2,4,6,10,11`) | 19.10 | 84 | 100 |

Every lower-thread setting fell below 95% of its neighboring eight-thread controls. The E-core-only run had the lowest peak, with a 37–38% throughput cost against its two controls.

The sustained comparison encoded the technical monograph prompt from `tools/bench_compare.py` with the Qwen4 reasoning-off template. It used `lfmolith run --ids … --ctx 2048 -n 1600 --temp 0 --top-k 1 --repeat-penalty 1 --no-spec --no-gpu --profile --pin -t 8`. The 118-token prompt and all 1,600 generated token IDs matched across the three runs.

| Run | Spin iterations | Prefill (tok/s) | TG (tok/s) | Decode time (s) | Late package (°C) | Peak package (°C) |
|---|---:|---:|---:|---:|---:|---:|
| Control before | 250,000 | 34.6 | 19.39 | 82.5 | 76 | 87 |
| Candidate | 2,000 | 80.1 | 20.92 | 76.4 | 77 | 88 |
| Control after | 250,000 | 90.0 | 22.99 | 69.5 | 76 | 92 |

Prefill and decode throughput varied substantially between controls. The 2,000-iteration budget was 1 °C warmer in the final 20 seconds than both controls. The measurements support the existing eight-thread setting and default spin budget for this workload. In the faster sustained control, routed experts took 13.46 ms/token (31.0%), GDN took 11.07 ms/token (25.5%), and the head took 5.86 ms/token (13.5%). The shared expert accounted for 1.70 ms/token (3.9%). Use these observed shares to size the next experiments. [Per-run measurements](../bench/20261209_qwen4_tg_thermal_38d1cec.csv)

### Head-only GPU measurements (2026-12-09)

The Arc experiment used AC power, the `performance` profile, eight pinned threads, and the default spin budget. Both arms used `--gpu --gpu-min-n 4096 --profile` to keep the trunk on the CPU and toggled `--gpu-head`. The `tg256` screen took the median of three passes per run. The GPU prototype using ordinary integer multiplication took 9.76 ms/token in the head. Packed signed INT8 dot products reduced it to 8.39 ms/token, with total decode at 22.36 tok/s versus 23.46–23.70 tok/s for its adjacent CPU controls.

The sustained test used the same 118-token prompt as the spin comparison and matched all 1,600 generated token IDs across the two CPU runs and the packed-dot GPU run.

| Head | TG (tok/s) | Head (ms/token) | Late package (°C) | Peak package (°C) |
|---|---:|---:|---:|---:|
| CPU control before | 20.47 | 5.84 | 77 | 87 |
| GPU packed dot | 21.02 | 8.62 | 77 | 88 |
| CPU control after | 22.24 | 5.75 | 77 | 91 |

The first CPU control had substantially slower prefill and routed-expert execution. The GPU head was slower in both comparisons, and all sustained runs reached the same late-window package temperature. The branch retains the prototype behind `--gpu-head`. [Per-run measurements](../bench/20261209_qwen4_gpu_head.csv)


### Follow-up head and shared-expert experiments (2026-12-09)

The isolated head test used the model's actual 248,320 × 2,048 Q6_K output
tensor and one fixed Q8 input. Each row reports the median of 192 calls after
eight warmups. The 35 ms gap approximates the idle interval between head
calls during CPU trunk execution. All variants matched the CPU output bit for
bit on that input.

| Kernel | Back-to-back (ms) | 35 ms gap (ms) |
|---|---:|---:|
| Packed control before | 6.672 | 17.205 |
| Compact Q6_K | 6.600 | 18.178 |
| Two rows per lane | 6.597 | 10.430 |
| Packed control after | 6.672 | 16.263 |

The compact kernel transposes the original GGUF bits into eight-row groups
and reuses the existing scales. It reads from a 210-byte representation per
256 weights, down from 274 bytes. The two-row kernel reuses each Q8 activation
load while keeping separate accumulators for the two rows. It had the largest
gain with an idle gap. Kernel and wall time were close for back-to-back calls.

Sampled during the initial full-model run, the packed head took about
17.6 ms on the device after the CPU trunk and 14.6 ms when immediately repeated.
Host quantization was about 0.001 ms and the logits copy about 0.08 ms.
The initial sweep was stopped under sustained host I/O pressure. That
run measures the timing split under those conditions.

The synthetic MoE test used one layer with model-sized dimensions, eight
pinned CPU workers, and 128 inputs with varied routes. It alternated control
and fusion across eight trials and matched all output bytes. The control
trials took 329.9–332.9 µs per layer and the fused trials took 328.2–329.3 µs.
This corresponds to roughly 0.1 ms saved across 40 layers at the median.
Fused shared-expert compute moves into the routed-expert profile bucket.
Package energy was unavailable through both powercap and perf.
[Per-trial measurements](../bench/20261209_qwen4_decode_experiments.csv)

The 64-token greedy runs matched all token IDs. The first CPU control was
cold and spent 96.12 ms/token in routed experts. The warmed CPU control ran
at 22.55 tok/s with a 5.90 ms head. Two rows per lane reached 22.59 tok/s
with an 8.13 ms head, and compact Q6_K reached 20.07 tok/s with a 13.51 ms
head. Fusion reached 23.89 tok/s. The run length is suitable for screening
and parity checks.

The follow-up sustained runs used the same 118-token prompt, 1,600 generated
tokens, and default spin budget with eight pinned workers on AC in the
`performance` profile. The CPU and GPU arms both loaded the GPU backend
with `--gpu-min-n 4096` to keep the trunk on CPU. All five sequences matched
the previous sustained runs token for token.

| Variant | Prefill (tok/s) | TG (tok/s) | Head (ms/token) | Late package (°C) | Peak package (°C) |
|---|---:|---:|---:|---:|---:|
| CPU control before | 92.6 | 20.09 | 5.99 | 94.0 | 96 |
| GPU packed | 89.6 | 20.62 | 8.71 | 90.0 | 94 |
| GPU two rows per lane | 92.6 | 21.58 | 8.25 | 89.5 | 93 |
| CPU shared-expert fusion | 90.7 | 21.78 | 5.85 | 97.0 | 98 |
| CPU control after | 88.9 | 23.33 | 5.88 | 100.0 | 101 |

Two rows per lane saved 0.46 ms/token in the GPU head and measured 4.5–10.5 °C
cooler than the CPU controls in the final 20 seconds. It delivered 92.5%
of the closing CPU control's throughput. Routed experts and PLE varied
between runs, contributing to the throughput spread. Shared-expert fusion
fell between the CPU controls for throughput and temperature. These are
single sustained runs per candidate, with the two CPU controls framing the
observed variability. [Full-model measurements](../bench/20261209_qwen4_decode_full_model.csv)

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
   - The CPU routed path already prepares the quantized input for the shared expert. Profile the shared expert's gate/up, activation quantization, and down jobs to measure the remaining barrier cost.
   - Test running the shared expert in the routed gate/up and down jobs. Preserve the existing quantization formats, routed accumulation order, and final sigmoid-gated addition. Verify parity before attributing any speedup to fewer barriers.
2. **3B — Routed activation fusion already present (`src/ops.c:4447`)**:
   - `q4_moe_gu_job` computes `SiLU(g)*u` and quantizes each block directly into the Q8 activation buffer. `q4_moe_down_job` consumes that buffer.
3. **3C — Non-Temporal Streaming Prefetch (`_MM_HINT_NTA`) for MoE Weights (`src/quant.c`, `src/ops.c`)**:
   - Routed MoE weights (`17.45 GB` total, ~545 MB/tok) have zero temporal reuse within a token, yet standard loads evict hot `gdn` recurrent states (`60 MB` across 30 layers) and `x_q8` activations from L2/L3.
   - A/B test `_mm_prefetch(..., _MM_HINT_NTA)` (2–4 blocks ahead) in `dot2xN_iq4_xs_q8`, `dot2xN_q4_K_q8`, and `B=1` `q4_moe_gu_job` / `q4_moe_down_job`. Use `--profile` to identify the affected operators and require a repeatable throughput win before keeping a change.
4. **3D — Cut Remaining Per-Layer Barriers in `hc_mix` / `gdn` / `hc_combine` (`src/engine.c`, `src/ops.c`)**:
   - Profile with `--profile` after 3A–3C and check `hc` and `gdn` ms/tok. Merge back-to-back lightweight elementwise `pool_run` calls if profiling shows a material barrier cost at `B=1`.

---

## 6. Recommended Execution Order & Acceptance Criteria

1. **Step 1 (Baseline and Track 2 sweep)**:
   - `38d1cec` implements `LFMX_SPIN_ITERS`. See the [AC measurements](#ac-measurements-on-38d1cec-2026-12-09) for the spin, thread-count, and affinity results.
2. **Step 2 (Track 3 CPU optimizations)**:
   - Profile and A/B test 3A (shared-expert fusion) and 3C (`_MM_HINT_NTA`) independently. Keep verified wins.
3. **Step 3 (Track 1 GPU `n=1` GEMV Offload — ~2–4 hours)**:
   - The Q6_K head-only prototype passed token parity and missed the throughput and sustained temperature targets. See the measurements above before extending the path to routed experts.
   - Implement & verify `gemv_iq4_nl_f16_grouped_gu_silu` + `gemv_q4_1_f16_grouped_gu_silu` + `grouped_down_acc` for `moe_exps` + `shexp`.
   - Benchmark full `tg256` (`--gpu-tg` vs `--no-gpu-tg` vs `llama-sycl`) comparing **both `tok/s` AND steady-state `x86_pkg_temp` / fan noise**.
4. **Final Verification Before Merge**:
   - `make clean && make -j && make check` (0 warnings, 0 failures).
   - 16/16+ greedy token parity (`--temp 0`) between CPU TG, GPU TG, and `llama-sycl`.
   - Update `docs/bench/qwen4_35b_a3b_compare_tg*.png` (and `README.md` if merging to `main`).

---

## 7. Track 3C & Track 1a Measured Results (`perf/qwen4-tg-thermal`)

### Track 3C — `_MM_HINT_NTA` Prefetch A/B Test
- Tested replacing `_MM_HINT_T0` with `_MM_HINT_NTA` in `dot4_iq4_xs_q8` and `dot4_q4_K_q8` (`src/core/quant.c`) on `tg128` (`--reps 3 --profile -t 8`, `flock`):
  - Baseline (`_MM_HINT_T0`): **22.23 tok/s**
  - Candidate (`_MM_HINT_NTA`): **22.04 tok/s** (`gdn=11.33 ms`, `moe_exps=14.78 ms`)
- Reverted cleanly because `_MM_HINT_NTA` showed no repeatable throughput gain.

### Track 1a — Subgroup-Reduction GPU `n=1` GEMV (`--gpu-tg` / `--no-gpu-tg`)
- Implemented 8 `xe-lp` `sg_size=16` subgroup-reduction GEMV kernels in `src/gpu/cl/gemv.cl` (`gemv_iq4_nl_f16_grouped_gu_silu`, `gemv_q4_1_f16_grouped_gu_silu`, `gemv_iq4_nl_f16_grouped_down_acc`, `gemv_q4_1_f16_grouped_down_acc`, `gemv_q8_0_f16_gu_silu`, `gemv_q8_0_f16`, `gemv_iq4_nl_f16`, `gemv_q4_1_f16`) wired into `LFM_GPU_KERNELS(X)`, `qwen4_moe_gpu_tg`, and `run_q4_shexp_gpu`.
- **Greedy parity** (`"The capital of France is"`, `--temp 0 -n 64 --no-spec`): **64/64 exact token match** (`--gpu-tg` vs `--no-gpu-tg`).
- **Hardware constraint**: `zeDeviceGetMemoryAccessProperties` reports `sharedSystemAllocCapabilities=0` on this host, so mmap'd MoE experts (`17.45 GB`) cannot be read directly by Level Zero and must be staged/repacked per token into USM (`moe_stage`, ~510 MB/tok).

| Mode | `tg128` (tok/s, med/3) | Sustained `-n 600` (tok/s) | Late `x86_pkg_temp` (°C) | Peak `x86_pkg_temp` (°C) | Late `coretemp` (°C) | Peak `coretemp` (°C) |
|---|---:|---:|---:|---:|---:|---:|
| CPU baseline (`--no-gpu-tg`) | **21.28** | 10.68 | 65.0 | 84.0 | 65.5 | 77.0 |
| GPU TG (`--gpu-tg`) | 8.30 | **11.00** | 64.0 | **71.0** | 64.0 | **71.0** |
| GPU TG + Head (`--gpu-tg --gpu-head`) | 6.03 | 10.82 | 64.0 | 97.0 | 64.0 | 97.0 |

- **Default recommendation**: Keep `--gpu-tg` **opt-in (`default off`)** since warm `tg128` is 39% of CPU throughput (`8.30` vs `21.28 tok/s`) due to per-token CPU→USM expert staging (`moe_exps=31.51 ms`, `shexp=33.25 ms` including GPU sync), and late steady-state package temp is only 1 °C cooler (`64.0` vs `65.0 °C`), though peak package temp drops by 13 °C (`71.0` vs `84.0 °C`).
