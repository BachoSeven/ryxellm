# Bonsai MTP Grouped FFN Baseline (`ops_mm` + `lfm_pool`)

Date: 2026-11-28; base commit: `fac9702` on branch `perf/bonsai-mtp-projection`.
Benchmark: `./bench/bench_bonsai_mtp --grouped-ffn --threads 10` (6 samples per arm after warmup, instrumentation OFF for promotion timings, separate diagnostic pass for worker busy/wait balance).

## Environment & Memory Configuration

- **CPU**: Intel Core Ultra 7 255H (16 cores, no SMT): 6 P-cores (`cpu0..5`), 8 E-cores in 2 L2 clusters (`cpu6..9`, `cpu10..13`), 2 LP-E-cores (`cpu14..15`).
- **LLC (L3)**: 24.00 MiB (`24576 KiB`).
- **Allocation & Pages**: 64-byte aligned (`posix_memalign`), pre-touched every 4096 B page, THP `[always] madvise never`, 512.00 MiB cap (`cap_constrained=0` for all shapes).
- **Power / Host State**:
  - Pre-run: `ACAD=1` (AC online), `platform_profile=performance`, `load average: 0.11, 0.52, 1.07`.
  - Post-run: `ACAD=1` (AC online), `platform_profile=performance`, `load average: 0.90, 0.68, 1.12`.
- **Affinity (`nt=10`, `pool_default_threads()=8`)**:
  `t0=cpu0(P) t1=cpu1(P) t2=cpu2(P) t3=cpu3(P) t4=cpu4(P) t5=cpu5(P) t6=cpu6(E) t7=cpu10(E) t8=cpu7(E) t9=cpu11(E)`

## Exactness

- **PASS**: Bitwise exact (`memcmp`) between `nt=1` and `nt=10` `ops_mm`, and between `prep_gemm` (`no_had=0`) and `isolated_gemm` (`no_had=1`), across `gate_up` (`in=5120, out=17408 x 2, n=4`), `down` (`in=17408, out=5120, n=1/2/3/4/5/8`), padded output stride (`ld=5184`), tail rows (`out=19, 25`), and nonuniform `PTQ1_0` scales.

## Baseline Timings (`nt=10`, `max_g=64, min_g=16`)

| Shape | Mode | Stage | n | ld | Ring | Total MiB | LLC Mult | Median (ms) | Min..Max (ms) | Repacked GB/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gate_up` (`5120->17408x2`) | stream | `prep_gemm` | 4 | 17408 | 3 | 135.47 | 5.64x | 0.6134 | 0.6127..0.6148 | 77.19 |
| `gate_up` (`5120->17408x2`) | stream | `isolated_gemm` | 4 | 17408 | 3 | 135.47 | 5.64x | 0.6149 | 0.6102..0.6160 | 77.01 |
| `gate_up` (`5120->17408x2`) | cached | `prep_gemm` | 4 | 17408 | 1 | 45.16 | 1.88x | 0.6106 | 0.6061..0.6114 | 77.55 |
| `gate_up` (`5120->17408x2`) | cached | `isolated_gemm` | 4 | 17408 | 1 | 45.16 | 1.88x | 0.5958 | 0.5929..0.6011 | 79.47 |
| `down_n1` (`17408->5120`) | stream | `prep_gemm` | 1 | 5120 | 5 | 112.89 | 4.70x | 0.2098 | 0.2042..0.2105 | 112.86 |
| `down_n1` (`17408->5120`) | stream | `isolated_gemm` | 1 | 5120 | 5 | 112.89 | 4.70x | 0.1983 | 0.1948..0.2129 | 119.37 |
| `down_n1` (`17408->5120`) | cached | `isolated_gemm` | 1 | 5120 | 1 | 22.58 | 0.94x | 0.0906 | 0.0900..0.1017 | 261.30 |
| `down_n2` (`17408->5120`) | stream | `prep_gemm` | 2 | 5120 | 5 | 112.89 | 4.70x | 0.2223 | 0.2204..0.2237 | 106.50 |
| `down_n2` (`17408->5120`) | stream | `isolated_gemm` | 2 | 5120 | 5 | 112.89 | 4.70x | 0.2095 | 0.2073..0.2109 | 113.00 |
| `down_n3` (`17408->5120`) | stream | `prep_gemm` | 3 | 5120 | 5 | 112.89 | 4.70x | 0.2584 | 0.2567..0.2645 | 91.62 |
| `down_n3` (`17408->5120`) | stream | `isolated_gemm` | 3 | 5120 | 5 | 112.89 | 4.70x | 0.2412 | 0.2399..0.2420 | 98.17 |
| `down_n4` (`17408->5120`) | stream | `prep_gemm` | 4 | 5120 | 5 | 112.89 | 4.70x | 0.3046 | 0.3037..0.3065 | 77.74 |
| `down_n4` (`17408->5120`) | stream | `isolated_gemm` | 4 | 5120 | 5 | 112.89 | 4.70x | 0.2933 | 0.2917..0.2953 | 80.71 |
| `down_n4` (`17408->5120`) | cached | `isolated_gemm` | 4 | 5120 | 1 | 22.58 | 0.94x | 0.2865 | 0.2773..0.2879 | 82.62 |
| `down_n5` (`17408->5120`) | stream | `prep_gemm` | 5 | 5120 | 5 | 112.89 | 4.70x | 0.3885 | 0.3870..0.3900 | 60.94 |
| `down_n5` (`17408->5120`) | stream | `isolated_gemm` | 5 | 5120 | 5 | 112.89 | 4.70x | 0.3767 | 0.3741..0.3782 | 62.84 |
| `down_n8` (`17408->5120`) | stream | `prep_gemm` | 8 | 5120 | 5 | 112.89 | 4.70x | 0.5801 | 0.5706..0.5835 | 40.81 |
| `down_n8` (`17408->5120`) | stream | `isolated_gemm` | 8 | 5120 | 5 | 112.89 | 4.70x | 0.5623 | 0.5598..0.5629 | 42.11 |
| `down_n4_pad` (`17408->5120`) | stream | `prep_gemm` | 4 | 5184 | 5 | 112.89 | 4.70x | 0.3061 | 0.3053..0.3125 | 77.35 |
| `down_n4_pad` (`17408->5120`) | stream | `isolated_gemm` | 4 | 5184 | 5 | 112.89 | 4.70x | 0.2934 | 0.2920..0.2942 | 80.68 |

## Diagnostic Worker Balance (`nt=10`, `max_g=64, min_g=16`)

- **`gate_up`** (`wall_ms=0.6160`):
  - P-cores (`t0..t5`): `busy=0.613 ms`, `wait=0.003 ms`, `4157..4390` rows (`73.8..77.8` chunks)
  - E-cores (`t6..t9`): `busy=0.614 ms`, `wait=0.002 ms`, `2281..2310` rows (`40.2..40.7` chunks)
- **`down_n4`** (`wall_ms=0.3028`):
  - P-cores (`t0..t5`): `busy=0.294..0.295 ms`, `wait=0.008..0.009 ms`, `602..652` rows (`18.4..19.8` chunks)
  - E-cores (`t6..t9`): `busy=0.296..0.297 ms`, `wait=0.006..0.007 ms`, `342..344` rows (`9.6..9.7` chunks)

## Key Observations

1. **Queue balance is already near-ideal**: guided scheduling (`max_g=64, min_g=16`) naturally gives P-cores ~1.88x as many rows as E-cores with only 2–3 us (0.3–0.5%) tail wait on `gate_up` and 6–9 us (~2–3%) on `down_n4`.
2. **Batch `n=4` is compute/instruction-bound, not DRAM-bandwidth-bound**: `down_n1` streams at 119.37 GB/s (vs 261.30 GB/s cached), whereas `down_n4` streams at 80.71 GB/s (vs 82.62 GB/s cached) and `gate_up` (`n=4`) streams at 77.01 GB/s (vs 79.47 GB/s cached).
