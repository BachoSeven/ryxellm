# Bonsai MTP Scheduling & Prefetch Experiments

Date: 2026-11-28; base commit: `9c3cbd0` on branch `perf/bonsai-mtp-projection`.
Benchmark: `./bench/bench_bonsai_mtp --sweep-workers`, `--sweep-grain`, `--sweep-prefetch`, `--grouped-ffn --threads 12 --no-cached`.
All runs executed serially under `/tmp/lfmolith-perf.lock` on Intel Core Ultra 7 255H (`ACAD=1`, `platform_profile=performance`).

## Exactness

- **PASS**: Every candidate arm passed bitwise `memcmp` exactness against production `ops_mm` (`64/16`, `RP_PF_BLK=12`) on `gate_up` (`n=4`) and `down_n4` (`n=4`), and `nt=12` passed bitwise `memcmp` exactness against `nt=1` across all companion shapes (`down_n1..n8`, padded `ld=5184`, tail rows `out=19, 25`).

## Experiment 1: Worker Count Sweep (`6 / 8 / 10 / 12`, `max_g=64, min_g=16`)

Affinity mapping:
- `nt=6`: `t0..5=cpu0..5(P)`
- `nt=8`: `t0..5=cpu0..5(P) t6=cpu6(E) t7=cpu10(E)`
- `nt=10`: `t0..5=cpu0..5(P) t6=cpu6(E) t7=cpu10(E) t8=cpu7(E) t9=cpu11(E)`
- `nt=12`: `t0..5=cpu0..5(P) t6=cpu6(E) t7=cpu10(E) t8=cpu7(E) t9=cpu11(E) t10=cpu8(E) t11=cpu12(E)`

### Bracket 1 (`control(10) / candidate(W) / control(10)`)

| Workers | Shape | Ctrl1 (ms) | Cand (ms) | Ctrl2 (ms) | Speedup vs min ctrl |
|---:|---|---:|---:|---:|---:|
| 6 | `gate_up` | 0.6168 | 0.8180 | 0.6222 | -32.61% |
| 6 | `down_n4` | 0.2894 | 0.3784 | 0.2904 | -30.76% |
| 8 | `gate_up` | 0.6222 | 0.7191 | 0.6380 | -15.57% |
| 8 | `down_n4` | 0.2901 | 0.3248 | 0.2904 | -11.93% |
| 10 | `gate_up` | 0.6208 | 0.6255 | 0.6212 | -0.77% |
| 10 | `down_n4` | 0.2902 | 0.2899 | 0.2914 | +0.12% |
| 12 | `gate_up` | 0.6200 | 0.5703 | 0.6244 | **+8.02%** |
| 12 | `down_n4` | 0.2923 | 0.2683 | 0.2930 | **+8.21%** |

### Bracket 2 (Independent repeat)

| Workers | Shape | Ctrl1 (ms) | Cand (ms) | Ctrl2 (ms) | Speedup vs min ctrl |
|---:|---|---:|---:|---:|---:|
| 6 | `gate_up` | 0.6177 | 0.8147 | 0.6234 | -31.90% |
| 6 | `down_n4` | 0.2937 | 0.3893 | 0.2940 | -32.52% |
| 8 | `gate_up` | 0.6261 | 0.7127 | 0.6319 | -13.84% |
| 8 | `down_n4` | 0.2978 | 0.3343 | 0.2950 | -13.33% |
| 10 | `gate_up` | 0.6321 | 0.6328 | 0.6354 | -0.11% |
| 10 | `down_n4` | 0.2989 | 0.2991 | 0.2989 | -0.08% |
| 12 | `gate_up` | 0.6382 | 0.5752 | 0.6340 | **+9.28%** |
| 12 | `down_n4` | 0.3001 | 0.2722 | 0.2999 | **+9.24%** |

### Companion Check at `nt=12` (`--grouped-ffn --threads 12 --no-cached`)

| Shape | Stage | `nt=10` (ms) | `nt=12` (ms) | `nt=12` GB/s | Delta |
|---|---|---:|---:|---:|---:|
| `gate_up` | `prep_gemm` | 0.6134 | 0.5658 | 83.69 | +7.76% |
| `gate_up` | `isolated_gemm` | 0.6149 | 0.5622 | 84.23 | +8.57% |
| `down_n1` | `isolated_gemm` | 0.1983 | 0.1969 | 120.24 | +0.71% |
| `down_n2` | `isolated_gemm` | 0.2095 | 0.2050 | 115.47 | +2.15% |
| `down_n3` | `isolated_gemm` | 0.2412 | 0.2291 | 103.33 | +5.02% |
| `down_n4` | `isolated_gemm` | 0.2933 | 0.2650 | 89.33 | +9.65% |
| `down_n5` | `isolated_gemm` | 0.3767 | 0.3430 | 69.03 | +8.95% |
| `down_n8` | `isolated_gemm` | 0.5623 | 0.5117 | 46.27 | +9.00% |
| `down_n4_pad` | `isolated_gemm` | 0.2934 | 0.2651 | 89.31 | +9.65% |

Note: Per `docs/BONSAI_MTP_NEXT_PLAN.md`, a global worker sweep is diagnostic and does not justify changing `pool_default_threads()` or `src/ops.c`/`src/quant.c` without full-model E2E evaluation.

## Experiment 2: Guided Queue Grain Sweep (`max_g / min_g` vs `64 / 16`)

### At `nt=10`

| `max_g / min_g` | `gate_up` Ctrl1 / Cand / Ctrl2 (ms) | `gate_up` vs min ctrl | `down_n4` Ctrl1 / Cand / Ctrl2 (ms) | `down_n4` vs min ctrl |
|---:|---|---:|---|---:|
| `32 / 16` | 0.6164 / 0.6190 / 0.6222 | -0.42% | 0.2952 / 0.2928 / 0.2890 | -1.31% |
| `48 / 16` | 0.6292 / 0.6269 / 0.6297 | +0.36% | 0.2916 / 0.2903 / 0.2922 | +0.45% |
| `96 / 16` | 0.6305 / 0.6269 / 0.6329 | +0.57% | 0.2931 / 0.2926 / 0.2935 | +0.16% |
| `128 / 16` | 0.6331 / 0.6255 / 0.6326 | +1.12% | 0.2940 / 0.2930 / 0.2941 | +0.33% |
| `256 / 16` | 0.6364 / 0.6300 / 0.6353 | +0.83% | 0.2942 / 0.2933 / 0.2948 | +0.29% |
| `64 / 8` | 0.6338 / 0.6372 / 0.6338 | -0.54% | 0.2940 / 0.3262 / 0.2947 | -10.97% |
| `64 / 32` | 0.6390 / 0.6331 / 0.6357 | +0.41% | 0.2973 / 0.2959 / 0.2953 | -0.20% |
| `64 / 64` | 0.6356 / 0.6386 / 0.6352 | -0.52% | 0.2984 / 0.3199 / 0.2991 | -7.19% |

### At `nt=12`

| `max_g / min_g` | `gate_up` Ctrl1 / Cand / Ctrl2 (ms) | `gate_up` vs min ctrl | `down_n4` Ctrl1 / Cand / Ctrl2 (ms) | `down_n4` vs min ctrl |
|---:|---|---:|---|---:|
| `32 / 16` | 0.5649 / 0.5704 / 0.5685 | -0.99% | 0.2669 / 0.2693 / 0.2684 | -0.90% |
| `48 / 16` | 0.5695 / 0.5704 / 0.5730 | -0.15% | 0.2796 / 0.2902 / 0.2693 | -7.74% |
| `96 / 16` | 0.5732 / 0.5687 / 0.5734 | +0.79% | 0.2716 / 0.2735 / 0.2707 | -1.04% |
| `128 / 16` | 0.5767 / 0.5739 / 0.5875 | +0.49% | 0.2704 / 0.2688 / 0.2698 | +0.38% |
| `256 / 16` | 0.5802 / 0.5691 / 0.5750 | +1.03% | 0.2703 / 0.2725 / 0.2712 | -0.81% |
| `64 / 8` | 0.5763 / 0.5938 / 0.5765 | -3.05% | 0.2713 / 0.3018 / 0.2754 | -11.22% |
| `64 / 32` | 0.5769 / 0.5768 / 0.5834 | +0.01% | 0.2741 / 0.2798 / 0.2735 | -2.29% |
| `64 / 64` | 0.5982 / 0.5866 / 0.5790 | -1.32% | 0.2755 / 0.2896 / 0.2730 | -6.09% |

## Experiment 3: PTQ Prefetch Distance Sweep (`nt=10`, `max_g=64, min_g=16`)

| `RP_PF_BLK` | `gate_up` Ctrl1 / Cand / Ctrl2 (ms) | `gate_up` vs min ctrl | `down_n4` Ctrl1 / Cand / Ctrl2 (ms) | `down_n4` vs min ctrl |
|---:|---|---:|---|---:|
| `0` (disabled) | 0.6227 / 0.6455 / 0.6203 | -4.07% | 0.2952 / 0.3130 / 0.2960 | -6.02% |
| `4` | 0.6268 / 0.6378 / 0.6266 | -1.79% | 0.2955 / 0.3081 / 0.2982 | -4.27% |
| `8` | 0.6298 / 0.6372 / 0.6283 | -1.42% | 0.2992 / 0.3085 / 0.3006 | -3.10% |
| `12` (control-equiv) | 0.6329 / 0.6362 / 0.6339 | -0.51% | 0.3003 / 0.3043 / 0.3001 | -1.40% |
| `16` | 0.6394 / 0.6475 / 0.6378 | -1.52% | 0.3014 / 0.3043 / 0.3015 | -0.97% |
| `24` | 0.6353 / 0.6482 / 0.6363 | -2.03% | 0.3021 / 0.3039 / 0.3022 | -0.61% |

## Verdict & Next Step

- **Gate 4 Verdict**: **NO PROMOTION** to `src/ops.c` or `src/quant.c`. Both `max_g=64, min_g=16` and `RP_PF_BLK=12` are already on the plateau, and queue imbalance is `< 0.5%` on `gate_up`.
- **Recommended Next Step (Section 3)**: **Instruction/unpack scheduling** in `gemm16_ptq1_0_4` (and `gemm16_ptq1_0_3` / `gemm8_ptq1_0`), NOT compact PTQ repack. Evidence:
  1. `down_n1` streams at `119.37 GB/s` (vs `261.30 GB/s` cached), whereas `n=4` (`gate_up` `77.01 GB/s` vs `79.47 GB/s` cached; `down_n4` `80.71 GB/s` vs `82.62 GB/s` cached) shows almost no streaming-vs-cached gap.
  2. Scaling from `nt=10` to `nt=12` yields `+8.0..9.6%` on `n=4` (`77 -> 84 GB/s` on `gate_up`, `81 -> 89 GB/s` on `down_n4`), confirming `n=4` is compute/instruction-bound rather than DRAM-bandwidth-bound.
