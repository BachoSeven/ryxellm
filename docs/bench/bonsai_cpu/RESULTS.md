# Ternary Bonsai 2.5 27B (`PTQ1_0`) Verification & Benchmarks

Model: `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`qwen35`, 64 trunk layers: 48 GDN + 16 global attention,
5933.5 MiB packed / 6490.0 MiB repacked, 1-layer `LFM_MTP_QWEN35_NEXTN` predictor).
Hardware: Intel Core Ultra 7 255H + Intel Arc 140T (`0x7d51`, Level Zero XMX); 8 worker threads unless noted.

## Architecture Summary

- **CPU repacked Q8 (`e->fp16 == 0` default)**: `repack_ptq1_0` converts base-3 `PTQ1_0` blocks into an 8-row grouped 2-bit ternary layout (`trit + 1` in `{0, 1, 2}`) shared with GPU USM buffers. CPU kernels (`dot8_ptq1_0`, `dot16_ptq1_0`, `gemm8_ptq1_0`, `gemm16_ptq1_0`) apply `q_dp_u8_i8` against `block_q8` activations after explicit signed block Walsh-Hadamard transforms (`block_size = 128`). `--fp16` remains available as an unquantized float reference path.
- **GPU XMX + Hadamard + Grouped GDN**: Level Zero OpenCL kernels (`gemm_ptq1_0_f16_xmx_slm64` for `--act-f16`, `gemm_ptq1_0_f32_xmx_slm64` for `--act-f32`, plus `hadamard_f16` / `hadamard_f32` supporting `gdn_v_grouped` head permutation on `out_proj`) accelerate prefill and GPU-dispatched batches.
- **Hybrid dispatch & NextN MTP**: Default auto mode (`gpu_min_n = 4`) runs prefill (`n >= 4`) on GPU XMX FP16 and small-batch decode/MTP verify (`n < 4`) on CPU repacked Q8; `--gpu` forces GPU dispatch at all batch sizes. `ops_head` preserves unrotated hidden states (`e->hlast`) for `--mtp`.

## Microbenchmark

`make bench/bench_ptq && ./bench/bench_ptq`; median of three invocations (each reporting median of 5 trials of 400 repetitions after 32 warmup reps, single thread, cached 256-row working set). Baseline uses `dot_f32` after row dequantization.

| Input width | Decoder ns/row | Native `dot_ptq1_0_f32` ns/row | Dequant + `dot_f32` ns/row | Repacked `dot16_ptq1_0` ns/row | Native speedup | `dot16` speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 5120 | 821.9 | 371.6 | 967.5 | 41.9 | 2.60× | 23.03× |
| 6144 | 987.7 | 440.9 | 1190.0 | 50.2 | 2.70× | 23.52× |
| 17408 | 2815.6 | 1267.4 | 3747.2 | 139.1 | 2.96× | 26.93× |

These are kernel measurements, not end-to-end throughput claims.

## End-to-End Throughput (`lfmolith bench`)

Measured with `-t 8 --reps 3 --depth 0` (median of 3). Each `--pp` size is measured in a separate invocation (`--tg 32` on `pp16`; `--tg 0` on `pp128`/`pp512`):

| Mode | `pp16` (tok/s) | `pp128` (tok/s) | `pp512` (tok/s) | `tg32` (tok/s) |
|---|---:|---:|---:|---:|
| Initial Phase 1–3 CPU float baseline (`--no-gpu`) | 2.66 | — | — | 2.49 (tg16) |
| CPU repacked Q8 (`--no-gpu`) | 34.05 | 34.78 | 32.30 | 11.45 |
| Forced GPU XMX FP16 (`--gpu --act-f16`) | 41.84 | 110.55 | 124.73 | 11.67 |
| Default auto (GPU XMX FP16 prefill + CPU Q8 decode) | 42.01 | 113.03 | 124.32 | 11.83 |

## MTP Speculative Decoding (`--temp 0 -n 128`)

- **Continuation prompt** (`"Walsh-Hadamard transforms help ternary weight quantization by"`, 13 tokens):
  - `--no-gpu` (no MTP): prefill `29.8 tok/s`, decode `11.98 tok/s`
  - Default auto (no MTP): prefill `34.6 tok/s`, decode `11.86 tok/s`
  - `--no-gpu --mtp` (`--profile`): prefill `29.0 tok/s`, decode `13.81 tok/s`, MTP `55/72 (76.4%)` (`13.69 tok/s` without `--profile`)
  - Default auto `--mtp` (`--profile`): prefill `31.7 tok/s`, decode `13.41 tok/s`, MTP `55/72 (76.4%)` (`13.47 tok/s` without `--profile`)
  - `--gpu --mtp --profile`: prefill `30.9 tok/s`, decode `13.18 tok/s`, MTP `55/72 (76.4%)`
- **ChatML-formatted prompt** (`<|im_start|>user\nWrite a concise explanation of how Walsh-Hadamard transforms help ternary weight quantization.<|im_end|>\n<|im_start|>assistant\n`, 26 tokens):
  - `--no-gpu --mtp --profile`: prefill `30.7 tok/s`, decode `13.88 tok/s`, MTP `57/70 (81.4%)`
  - Default auto `--mtp --profile`: prefill `52.5 tok/s`, decode `12.75 tok/s`, MTP `53/74 (71.6%)`
- Unformatted `"Write a concise explanation of how Walsh-Hadamard transforms help ternary weight quantization."` emits EOS after 2 tokens (`\n\n`) both with and without `--mtp`.

## Greedy Parity & Validation

- **Short prompt** (`"The capital of France is"`, 5 tokens, `--temp 0 -n 32`): all 6 modes (`--no-gpu`, `--no-gpu --fp16`, `--gpu --act-f16`, `--gpu --act-f32`, `--no-gpu --mtp`, `--gpu --mtp`) produced identical ` Paris.` (`mtp 1/1 (100.0%)`).
- **112-token technical paragraph** (spanning >64-token SLM tiles, `--temp 0 -n 32`): all 6 modes produced byte-for-byte identical 32-token output; both `--no-gpu --mtp` and `--gpu --mtp` achieved `mtp 12/19 (63.2%)`.
- `make check` passed all 11 C suites + 3 Python tests (`test_layout`: 38, `test_quant`: 807,013, `test_gguf`: 89, `test_tok`: 62, `test_engine`: 1,506, `test_reference`: 6, `test_tools`: 237, `test_streamer`: 268, `test_serve`: 111, `test_spec`: 114, `test_vision`: 131,102; Python: 3).
- Full runtime parity against Prism's external SYCL/Vulkan builds remains unverified locally (their installed builds require `libsycl.so.8` and MKL soname 2, while this system provides SYCL 9 and MKL soname 3). Vision encoding for Bonsai is not implemented.
- Format semantics were consulted in local Prism reference commit `0d29824ee6c1d2463200dae6e25bfd4da8b1d091`; implementation is independent.
