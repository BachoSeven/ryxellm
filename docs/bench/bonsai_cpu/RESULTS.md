# Ternary Bonsai 2.5 27B (`PTQ1_0`) Verification & Benchmarks

Model: `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`qwen35`, 64 trunk layers: 48 GDN + 16 global attention,
5933.5 MiB packed / 6490.0 MiB repacked, 1-layer `LFM_MTP_QWEN35_NEXTN` predictor).
Hardware: Intel Core Ultra 7 255H + Intel Arc 140T (`0x7d51`, Level Zero XMX); 8 worker threads unless noted.

## Architecture Summary

- **CPU repacked Q8 (`e->fp16 == 0` default)**: `repack_ptq1_0` converts base-3 `PTQ1_0` blocks into an 8-row grouped 2-bit ternary layout (`trit + 1` in `{0, 1, 2}`) shared with GPU USM buffers. CPU kernels (`dot8_ptq1_0`, `dot16_ptq1_0`, `gemm8_ptq1_0`, `gemm16_ptq1_0`) apply `q_dp_u8_i8` against `block_q8` activations after explicit signed block Walsh-Hadamard transforms (`block_size = 128`). `--fp16` remains available as an unquantized float reference path.
- **GPU XMX + Hadamard + Grouped GDN**: Level Zero OpenCL kernels (`gemm_ptq1_0_f16_xmx_slm64` for `--act-f16`, `gemm_ptq1_0_f32_xmx_slm64` for `--act-f32`, plus `hadamard_f16` / `hadamard_f32` supporting `gdn_v_grouped` head permutation on `out_proj`) accelerate prefill and GPU-dispatched batches.
- **Hybrid dispatch & NextN MTP**: Default auto mode (`gpu_min_n = 20` for `PTQ1_0` / `had_block`, `4` for other non-MoE models) runs prefill (`n >= 20`) on GPU XMX FP16 and small-batch decode/MTP verify (`n < 20`) on CPU repacked Q8; `--gpu` forces GPU dispatch at all batch sizes. `ops_head` preserves unrotated hidden states (`e->hlast`) for `--mtp`.

## Microbenchmark

`make bench/bench_ptq && ./bench/bench_ptq`; median of three invocations (each reporting median of 5 trials of 400 repetitions after 32 warmup reps, single thread, cached 256-row working set). Baseline uses `dot_f32` after row dequantization.

| Input width | Decoder ns/row | Native `dot_ptq1_0_f32` ns/row | Dequant + `dot_f32` ns/row | Repacked `dot16_ptq1_0` ns/row | Native speedup | `dot16` speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 5120 | 783.8 | 335.9 | 916.1 | 34.8 | 2.74× | 26.31× |
| 6144 | 940.3 | 403.0 | 1132.3 | 41.4 | 2.81× | 27.32× |
| 17408 | 2678.0 | 1144.4 | 3608.0 | 119.3 | 3.21× | 30.29× |

These are kernel measurements, not end-to-end throughput claims.

## End-to-End Throughput (`lfmolith bench`)

Measured with `--reps 3 --depth 0` (median of 3). Each `--pp` size is measured in a separate invocation (`--tg 32` on `pp16`; `--tg 0` on `pp128`/`pp512`):

| Mode | `pp16` (tok/s) | `pp128` (tok/s) | `pp512` (tok/s) | `tg32` (tok/s) |
|---|---:|---:|---:|---:|
| Initial Phase 1–3 CPU float baseline (`--no-gpu -t 8`) | 2.66 | — | — | 2.49 (tg16) |
| CPU repacked Q8 (`--no-gpu -t 8`) | 37.34 | 36.72 | 35.58 | 12.23 |
| Forced GPU XMX FP16 (`--gpu --act-f16 -t 8`) | 40.95 | 114.56 | 126.19 | 11.99 |
| Default auto (`-t 8`, pre-`gpu_min_n=20`) | 41.76 | 114.65 | 124.98 | 12.01 |
| CPU repacked Q8 (`--no-gpu -t 10`) | 43.93 | 43.34 | 41.35 | **12.54** |
| Forced GPU XMX FP16 (`--gpu --act-f16 -t 10`) | 41.14 | 108.36 | 124.98 | 12.42 |
| Default auto (`-t 10`, `gpu_min_n = 20`) | **43.96** | **114.99** | **125.81** | 12.28 |
| Bet 3 (`perf/bonsai-bet3-xmx`, `-t 10`, `--gpu --act-f16`) | — | 114.35 | 126.48 | — |
| Bet 3 (`perf/bonsai-bet3-xmx`, `-t 10`, `--gpu --act-q8`) | — | 123.42 | **140.19** | — |
| Bet 3 (`perf/bonsai-bet3-xmx`, `-t 10`, `auto`) | **54.18** | **125.25** | 140.04 | **13.00** |

Small-`pp` CPU vs GPU crossover (`-t 10 --reps 3 --depth 0`, median of 3):

| Batch `n` | `--no-gpu` (tok/s) | `--gpu --act-f16` (tok/s) | Winner |
|---:|---:|---:|---|
| `pp2` | **22.68** | 22.40 | CPU |
| `pp3` | **27.98** | 27.84 | CPU |
| `pp4` | **35.73** | 12.36 | CPU (2.89×) |
| `pp8` | **40.85** | 24.62 | CPU (1.66×) |
| `pp16` | **43.93** | 41.14 | CPU (1.07×) |
| `pp24` | 46.35 | **58.03** | GPU (1.25×) |
| `pp32` | 45.28 | **69.85** | GPU (1.54×) |

## MTP Speculative Decoding (`--temp 0 -n 128`)

- **Continuation prompt** (`"Walsh-Hadamard transforms help ternary weight quantization by"`, 13 tokens) & **ChatML prompt** (`<|im_start|>user\nWrite a concise explanation of how Walsh-Hadamard transforms help ternary weight quantization.<|im_end|>\n<|im_start|>assistant\n`, 26 tokens):
  - **Recommended fastest CLI**:
    - Short prompts / max decode: `--no-gpu -t 10 --mtp --mtp-draft 3 --mtp-p-min 0.5` -> **17.34 tok/s** (`mtp 68/83, 81.9%`, P1) and **19.71 tok/s** (`mtp 78/89, 87.6%`, P2).
    - Long prefill + fast MTP decode (hybrid): `-t 10 --mtp --mtp-draft 3 --mtp-p-min 0.5` (auto `gpu_min_n = 20`) -> **43.5–46.8 tok/s** prefill (up to **125.8 tok/s** at `pp512`) and **17.29 tok/s** (P1) / **17.07 tok/s** (P2) decode.
  - Thread sweep (`--mtp`, default `K=1`, P1): `--no-gpu` `-t 6`: 14.82, `-t 8`: 16.31, **`-t 10`: 17.11**, `-t 12`: 16.59, `-t 14`: 16.53 tok/s (`--pin` 16.86 vs `--no-pin` 16.47 at `-t 10`); `auto` `-t 6`: 14.14, `-t 8`: 15.46, `-t 10`: 15.07, **`-t 12`: 15.81**, `-t 14`: 15.45 tok/s (`--pin` 16.24 vs `--no-pin` 15.92 at `-t 12`).
  - Draft length `K` & `p_min` sweep (`--no-gpu -t 10 --mtp`):
    - `K=1, p_min=0.0`: 16.10 tok/s (P1, 76.4%), 17.05 tok/s (P2, 81.4%)
    - `K=2, p_min=0.0/0.3/0.5/0.7`: 16.80 / 16.45 / 13.96 / 16.48 tok/s (P1); 16.57 / 16.65 / 17.57 / 17.47 tok/s (P2)
    - `K=3, p_min=0.0/0.3/0.5/0.7`: 16.30 / 16.94 / **17.34** / 16.48 tok/s (P1); 17.69 / 18.55 / **19.71** / 18.60 tok/s (P2)
  - **Bet 1 (`perf/bonsai-bet1`, `-t 10`, `balanced` profile, Copy-on-Verify GDN + merged NextN pass)**:
    - `lfmolith bench` (`--reps 3 --depth 0`): `--no-gpu pp3` **14.13 tok/s** (`tg32` **9.17 tok/s**), `--no-gpu pp16` **15.52 tok/s** (`tg32` **9.35 tok/s**), `auto pp128` **72.28 tok/s** (`tg32` **9.11 tok/s**).
    - `MTP K=3, p_min=0.5` (`--temp 0 -n 128 -t 10`): P1 `--no-gpu` **9.99 tok/s** (`68/83, 81.9%`), `auto` **10.23 tok/s** (`68/83, 81.9%`); P2 `--no-gpu` **10.47 tok/s** (`78/89, 87.6%`), `auto` **10.13 tok/s** (`70/89, 78.7%`).

## Greedy Parity & Validation

- **Short prompt** (`"The capital of France is"`, 5 tokens, `--temp 0 -n 32`): all 6 modes (`--no-gpu`, `--no-gpu --fp16`, `--gpu --act-f16`, `--gpu --act-f32`, `--no-gpu --mtp`, `--gpu --mtp`) produced identical ` Paris.` (`mtp 1/1 (100.0%)`).
- **112-token technical paragraph** (spanning >64-token SLM tiles, `--temp 0 -n 32`): all 6 modes produced byte-for-byte identical 32-token output; both `--no-gpu --mtp` and `--gpu --mtp` achieved `mtp 12/19 (63.2%)`.
- `make check` passed all 11 C suites + 3 Python tests (`test_layout`: 38, `test_quant`: 807,013, `test_gguf`: 89, `test_tok`: 62, `test_engine`: 1,506, `test_reference`: 6, `test_tools`: 237, `test_streamer`: 268, `test_serve`: 111, `test_spec`: 114, `test_vision`: 131,102; Python: 3).
- Full runtime parity against Prism's external SYCL/Vulkan builds remains unverified locally (their installed builds require `libsycl.so.8` and MKL soname 2, while this system provides SYCL 9 and MKL soname 3). Vision encoding for Bonsai is not implemented.
- Format semantics were consulted in local Prism reference commit `0d29824ee6c1d2463200dae6e25bfd4da8b1d091`; implementation is independent.
