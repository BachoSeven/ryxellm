# Section 4A: Exact NextN Head Investigation

Date: 2026-11-28. Baseline commit: `3a0e37c` on branch `perf/bonsai-mtp-projection`.

## 1. Catch-Up & Discarded Logits Audit (`src/engine.c`, `src/ops.c`)

Inspected all callers of `mtp_run_qwen35` and `ops_head`:

- **`lfm_forward_impl`** (`src/engine.c:2197, 2202`) and **`mtp_flush_pending`** (`src/engine.c:2150`): both pass `logits = NULL` and `h_next_out = NULL`, so `ops_head` and `ops_rmsnorm(..., h_next_out)` are never invoked on catch-up/prefill calls.
- **`lfm_mtp_draft_impl`** (`src/engine.c:2731-2762`):
  - On `k == 0 && s->mtp_pend_n > 0`, `mtp_run_qwen35` runs the NextN trunk on `batch_n = s->mtp_pend_n + 1` tokens to update the NextN attention KV cache (`s->mtp_kc`, `s->mtp_vc`).
  - Inside `mtp_run_qwen35` (`src/engine.c:2543-2555`), `ops_head(&mf, logits)` is called only on the last micro-batch (`off + cn == n`) with `mf.all_logits = 0`.
  - Inside `ops_head` (`src/ops.c:948, 987`), `n_toks = f->all_logits ? f->n : 1` and `src_tok = f->all_logits ? t : (f->n - 1)`, so `ops_head` computes logits **only for the single final token** (`cn - 1`) needed for `k = 0` argmax and `p_min` confidence selection.
  - On `k + 1 == max_draft`, `next_h` is `NULL`, so `ops_rmsnorm(..., h_next_out)` is already skipped.
- **Finding**: Zero catch-up-only logits are computed or discarded, and no `ops_head` call is redundant.

## 2. `dot16_ptq1_0` Disassembly Audit (`build/quant.o`)

Disassembled `dot16_ptq1_0` (`objdump -d build/quant.o`, `0x17440..0x1769c`, compiled from `src/quant.c:2784-2837`):

- Unlike `gemm16_ptq1_0_{2,3,4}` prior to `3a0e37c`, `dot16_ptq1_0` (`ntok = 1`) **already pairs `qs0` and `qs1`** inside the `s = 0..3` inner loop (`0x174c3..0x17632`).
- Stack frame is `sub $0x10, %rsp`, used solely to save callee-saved `%rbx` and `%r12`.
- **0** stack spills in the `b128` / `s` loops (no `PTR` memory operands on `vpdpbusd`, no accumulator spills, and `-a[b].sigma` is computed/broadcast once per `s`).
- All 4 integer accumulators (`ymm2`, `ymm10`, `ymm11`, `ymm13`) and float accumulators (`ymm4`, `ymm5`, `ymm8`, `ymm9`) remain resident in YMM registers.

## 3. Verdict

- **No production change promoted.**
- The NextN full-vocabulary head (`[5120 -> 248320]` `PTQ1_0`, ~318 MB weight stream per call; `1610.154 ms` / ~7.79% of decode across 445 calls in `phase_profile`, ~3.62 ms/call) is already executing only the single required token per draft step with a spill-free `dot16_ptq1_0` kernel.
- Confidence scanning is ~0.22% of decode (`44.795 ms`), below the noise floor and not worth parallelizing at the risk of changing summation order.
