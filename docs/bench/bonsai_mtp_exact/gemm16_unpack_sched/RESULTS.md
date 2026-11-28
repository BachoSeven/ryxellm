# Section 3A: Instruction & Unpack Scheduling in `gemm16_ptq1_0_4`

Date: 2026-11-28. Baseline commit: `37f545a` on branch `perf/bonsai-mtp-projection`.
Target hardware: Intel Core Ultra 7 255H (Arrow Lake-H, 16 cores, AVX-VNNI), CPU-only (`--no-gpu`), 10 workers (`6 P + 4 E`), AC online, `platform_profile=performance`. All builds, tests, and benchmarks executed serially under `/tmp/lfmolith-perf.lock`.

## 1. Assembly-First Analysis (`objdump -d -M intel build/quant.o`)

Disassembling `gemm16_ptq1_0` (inlining `gemm16_ptq1_0_4`, `638` lines total; `gemm16_ptq1_0_4` spanning lines `75–480`) revealed severe register pressure and a stack-spill storm in the `s = 0..3` inner loop:

1. **Sequential `qs0` / `qs1` structure caused 16 activation-broadcast spills per `s`**:
   Because rows `0..7` (`qs0`) and rows `8..15` (`qs1`) were processed sequentially inside each `s` iteration, GCC hoisted 16 `vpbroadcastd` activation loads (`qa0..qa3`) out of `qs0` and spilled them to `[rbp-0x50..-0x390]`, then reloaded all 16 from the stack as memory operands in `qs1` (`vpdpbusd ymm, ymm15, YMMWORD PTR [rbp-0x50]`, 8 memory-operand `vpdpbusd`s in `qs1` alone).
2. **Accumulator spills**:
   `sum0[0..3]` / `sum1[0..3]` (8 YMMs) were spilled/reloaded per `b128`, and `bsum00..13` (8 YMMs) were spilled/reloaded per `s` (8 stores + 8 loads per `s`).
3. **Redundant `-sigma` broadcasts**:
   `-a[b].sigma` was computed and broadcast twice per token per `s` (once for `qs0`, once for `qs1`).
4. **Total stack traffic**:
   24 YMM stores + 24 YMM reloads = 48 stack memory ops (`1536` bytes) per `s` (32-element block), plus ALU port contention between `vpsrlw` and `vpdpbusd` on ports 0/1.

Promoted `build/quant.o` disassembly (`gemm16_ptq1_0`, `545` lines, down from `638`):
- **0** `vpdpbusd` instructions with memory operands (`PTR`).
- All 8 `ac` accumulators (`ac00..03`, `ac10..13`) remain in YMM registers across the `k = 0..3` loops with zero activation spills.

## 2. Prototyped Candidates & Exactness

All 3 candidates were prototyped in `bench/bench_bonsai_mtp.c` (`--bench-3a`) preserving integer correction, `a[b].d` / `w` FMA placement, and per-output reduction order:

- **`cand1` (`paired_q4`)**: Process `qs0` and `qs1` together per `(lo/hi, k)` inside `s`, sharing `-sigma` and `q0..q3` across `u0` and `u1`. (`416` asm lines, `71` YMM stack refs).
- **`cand2` (`paired_1q`)**: Process `qs0` and `qs1` together per `(lo/hi, k)` inside `s`, unpacking `u0` and `u1` and streaming one `vpbroadcastd` register `q` per token across `ac0t` and `ac1t`. (`407` asm lines, `64` YMM stack refs, **0** spills in `k` loop).
- **`cand3` (`split_nospill`)**: Run `s = 0..3` for `qs0` then `s = 0..3` for `qs1` inside `b128`, keeping `bsum00..03` (4 YMMs) + `ac0..3` (4 YMMs) in registers. (`442` asm lines, `39` YMM stack refs).

### Bitwise Exactness (`memcmp`)
All 3 candidates passed bitwise `memcmp` parity against `ops_mm` (control) on:
- Tail-row + nonuniform scale fixture (`in=512, out=53, ld=64, n=4`)
- `gate_up (n=4)`, `down_n4`, `down_n5`, `down_n8`, `down_n4_pad (ld=5184)`, `down_n1`, `down_n2`, `down_n3`.

## 3. Initial Candidate Screening (`nt=10`, 6 samples/arm, streaming LLC-rotating)

| Candidate | `gate_up (n=4)` ctrl1 / cand / ctrl2 (ms) | `gate_up` vs min(ctrl) | `down_n4` ctrl1 / cand / ctrl2 (ms) | `down_n4` vs min(ctrl) |
|---|---:|---:|---:|---:|
| `cand1` | 0.6329 / 0.5680 / 0.6295 | **+9.78%** | 0.3145 / 0.2676 / 0.3008 | **+11.04%** |
| `cand2` | 0.6274 / 0.5653 / 0.6323 | **+9.90%** | 0.3151 / 0.2625 / 0.3145 | **+16.53%** |
| `cand3` | 0.6309 / 0.6028 / 0.6293 | +4.21% | 0.3140 / 0.2800 / 0.3010 | +6.99% |

## 4. Gate 4 Multi-Sequence & Companion Qualification (`cand2`, `nt=10`, 2 independent sequences, 6 samples/arm)

| Shape | Seq 0 ctrl1 / cand / ctrl2 (ms) | Seq 0 vs min(ctrl) | Seq 1 ctrl1 / cand / ctrl2 (ms) | Seq 1 vs min(ctrl) |
|---|---:|---:|---:|---:|
| `gate_up (n=4)` | 0.6359 / 0.5671 / 0.6287 | **+9.80%** | 0.6281 / 0.5712 / 0.6299 | **+9.05%** |
| `down_n4` | 0.3003 / 0.2672 / 0.3019 | **+11.03%** | 0.3015 / 0.2647 / 0.3099 | **+12.21%** |
| `down_n5` | 0.3924 / 0.3530 / 0.3892 | **+9.31%** | 0.3883 / 0.3535 / 0.3937 | **+8.96%** |
| `down_n8` | 0.5855 / 0.5106 / 0.5892 | **+12.79%** | 0.5894 / 0.5122 / 0.5912 | **+13.09%** |
| `down_n4_pad` | 0.3063 / 0.2710 / 0.3077 | **+11.52%** | 0.3101 / 0.2734 / 0.3103 | **+11.85%** |
| `down_n1` | 0.2005 / 0.2033 / 0.1981 | -2.59% | 0.1968 / 0.1969 / 0.1969 | -0.06% |
| `down_n2` | 0.2108 / 0.2106 / 0.2107 | +0.04% | 0.2104 / 0.2107 / 0.2111 | -0.15% |
| `down_n3` | 0.2488 / 0.2490 / 0.2498 | -0.05% | 0.2504 / 0.2502 / 0.2519 | +0.09% |

**Gate 4 Verdict**: **PASS** (`+9.05%` and `+9.80%` on streaming `gate_up (n=4)` in two independent sequences, `>= 5%` threshold; `+8.96%..+13.09%` on `down_n4/n5/n8/n4_pad`; `<= 3%` noise on `n1..n3`; bitwise exact).

## 5. Promotion, `make check`, and E2E TG512 Bracket

- Promoted `cand2` into `src/quant.c` (`gemm16_ptq1_0_4`) and transferred the identical paired `qs0`+`qs1` pattern to `gemm16_ptq1_0_3` and `gemm16_ptq1_0_2`.
- `make check`: **0 failures** across all C unit/integration suites (`test_layout`: 38, `test_quant`: 819349, `test_gguf`: 89, `test_tok`: 62, `test_engine`: 1813, `test_reference`: 6, `test_tools`: 380, `test_streamer`: 1021, `test_serve`: 111, `test_spec`: 114, `test_vision`: 131102) and `tests/test_review_chat.py` (3 tests).
- Bounded E2E TG512 bracket (`lfmolith serve`, `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, `--no-gpu -t 10 --ctx 2048 --think --mtp --mtp-draft 3 --mtp-p-min 0.5 --temp 0 --top-k 1 --repeat-penalty 1.0 --no-profile`, `max_tokens=512`, `ignore_eos=true`):

| Arm | Prompt tok | Gen tok | PP tok/s | TG tok/s | Wall (s) | MTP accept | Output SHA-256 |
|---|---:|---:|---:|---:|---:|---|---|
| `ctrl1` | 86 | 512 | 45.4 | 24.1 | 23.142 | 343/409 (83.9%) | `2b2973cb94234a1e79d8dac5057a50d665fb09e2ccbfbe8d443ae980d6fe3bf3` |
| `cand`  | 86 | 512 | 46.9 | **24.9** | **22.337** | 343/409 (83.9%) | `2b2973cb94234a1e79d8dac5057a50d665fb09e2ccbfbe8d443ae980d6fe3bf3` |
| `ctrl2` | 86 | 512 | 41.2 | 23.7 | 23.650 | 343/409 (83.9%) | `2b2973cb94234a1e79d8dac5057a50d665fb09e2ccbfbe8d443ae980d6fe3bf3` |

- **E2E Gain**: `+3.3%` vs `ctrl1` (`+5.1%` vs `ctrl2`, `+4.2%` vs mean control), exceeding control drift (`1.7%`), with identical complete output SHA-256, token counts, and MTP accept trace.
