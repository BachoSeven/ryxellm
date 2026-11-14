# lfmolith

A self-contained C inference engine with **Intel Level Zero XMX GPU + AVX-VNNI hybrid acceleration** for **LiquidAI LFM3** text GGUF models (`LFM3-VL-2B-QAD-Q4_0.gguf`, `LFM3-1.7B-QAD-Q4_0.gguf`). Inspired by [Xenolith](https://github.com/simoneiacomino/xenolith) (minimal standalone C, hand-written kernels, exact ShortConv + KV checkpoint rewind, and an in-tree reference oracle).

* **Zero external framework dependencies**: Only `libc`, `libm`, `pthreads`, `libdl`, and `libreadline` (Intel Level Zero `libze_loader.so.1` is loaded dynamically via `dlopen` when available). No `llama.cpp` or SYCL runtime required.
* **Direct GGUF v3 & BPE Tokenizer**: Bounds-checked `mmap` reader, full tensor shape/type verification, and GPT-2 byte-level BPE tokenizer (`lfm2` regex pre-tokenizer + special tokens).
* **Hybrid AVX-VNNI CPU + Intel Arc XMX GPU Pipeline**:
  * **Prefill (`pp`)**: Full FP16 systolic XMX pipeline (`intel_sub_group_f16_f16_matrix_mad_k16`) with double-buffered SLM tiling, fused FFN Gate+Up+SiLU, GPU ShortConv, and fused RoPE + 32-query/WG GQA tiled FlashAttention with 4-key block online softmax. Reaches **~1,730 tok/s** at short context and sustains **~750–1,050 tok/s** across 8K–16K context.
  * **Decode (`tg`)**: Low-latency AVX-VNNI / AVX2 Q4_0 and Q6_K $\times$ Q8_K matvec kernels with zero-copy USM host-cached FP16 KV cache. Reaches **~85 tok/s** at short context and **~58–65 tok/s** at 16K context.
* **Agentic Chat REPL & OpenAI HTTP Server**:
  * Interactive multi-turn ChatML REPL (`lfmolith chat`) with streaming Markdown, collapsible `<think>` blocks, read-only agentic tools (`--tools read`: `read_file`, `glob_files`, `grep_files`), `Ctrl+O` display modes (`compact`, `standard`, `full`), and instant `/undo` via exact ShortConv + KV checkpoints.
  * OpenAI-compatible HTTP server (`lfmolith serve`) supporting `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, SSE streaming (`stream: true`), `reasoning_content`, and automatic prefix checkpoint caching.

## Benchmarks (`lfmolith` vs `llama.cpp`)

Measured on **Intel Core Ultra 7 255H** (Arrow Lake-H, AVX-VNNI) + **Intel Arc 140T** (`0x7d51`, XMX, shared LPDDR5x) using [`tools/bench_compare.py`](tools/bench_compare.py) (`lfmolith` `9dbd036` for `pp`, `8c7919a` for `tg`, vs `llama.cpp` `f2f85fb3` Vulkan & SYCL, 14 CPU threads):

| Model | Backend | `tg` 4K Avg (tok/s) | 4K Wall (s) | `pp512` @ d=0 | `pp1024` @ d=0 |
|---|---|---:|---:|---:|---:|
| **LFM3-1.7B Q4_0** | **`lfmolith`** | **73.4** | **55.8** | **1,865** | **2,000** |
| | `llama.cpp` (Vulkan) | 36.4 | 112.8 | 779 | 954 |
| | `llama.cpp` (SYCL) | 36.0 | 115.0 | 1,849 | 1,922 |
| **Qwen3.5-9B-Q4_0** | **`lfmolith`** | **17.3** | **236.2** | 416 | 423 |
| | `llama.cpp` (Vulkan) | 10.5 | 390.3 | 313 | 278 |
| | `llama.cpp` (SYCL) | 10.2 | 402.4 | **430** | **436** |
| **gemma-4-12B QAT UD-Q4_K_XL** | **`lfmolith`** | **11.5** | **357.0** | **288** | **280** |
| | `llama.cpp` (Vulkan) | 7.2 | 567.8 | 198 | 171 |
| | `llama.cpp` (SYCL) | 5.7 | 727.5 | 254 | 266 |

Across 4,096 generated tokens (`ctx = 5120`), `lfmolith` delivers **1.59x–2.04x** higher decode throughput than both `llama.cpp` Vulkan and SYCL across all three models, and leads or matches SYCL on prefill (`pp512–pp1024`) while beating SYCL **1.83x–2.47x** at `pp128`. Full CSVs are in [`docs/bench/`](docs/bench/).

![Token Generation Speed vs Context (~4K tokens)](docs/bench/20261114_1808_tg_compare_lfmolith-8c7919a_llama-vulkan-f2f85fb3_llama-sycl-f2f85fb3.png)

![Prefill Throughput Comparison (size x KV depth)](docs/bench/20261115_0031_pp_compare_lfmolith-9dbd036_llama-vulkan-f2f85fb3_llama-sycl-f2f85fb3.png)

## Build, test, run

```sh
# Download the GGUF model (~1 GB)
hf download LiquidAI/LFM3-VL-2B-GGUF LFM3-VL-2B-QAD-Q4_0.gguf \
  --local-dir ./models/liquidai-lfm3-vl-2b-gguf

make                       # ./bin/lfmolith, ./tools/mkgguf (compiles src/gpu.cl if ocloc + Level Zero headers exist)
make check                 # 9 C unit/reference test suites + Python tests (needs no real model)
make check-asan            # same under ASan + UBSan
make bench                 # kernel micro-benchmarks + synthetic full-size model benchmark
```

### CLI Usage

```sh
# Inspect GGUF architecture, hybrid conv/attention layer schedule, and tensor sizes
./bin/lfmolith info  models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf

# Interactive multi-turn ChatML REPL (/undo, /reset, /think, /display, /quit; Ctrl+O cycles view)
./bin/lfmolith chat  models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf --tools read

# Start an OpenAI-compatible HTTP server on http://127.0.0.1:8080/v1
./bin/lfmolith serve models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf --port 8080

# Single-shot completion
./bin/lfmolith run   models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf -p "Hello" -n 64

# Benchmark prefill (pp) and decode (tg) across context depths with per-operator profiling
./bin/lfmolith bench models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf \
  --pp 512 --tg 128 --depth 0,4096,8192,12288 --profile
```

### OpenAI-Compatible Server (`lfmolith serve`)

```sh
# List served model
curl http://127.0.0.1:8080/v1/models

# Chat completion (supports stream: true/false, temperature, max_tokens, stop, think)
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM3-VL-2B-QAD-Q4_0",
    "messages": [{"role": "user", "content": "Explain ShortConv in two sentences."}],
    "stream": true
  }'
```

## Throughput (`LFM3-VL-2B-QAD-Q4_0.gguf`)

Recorded via `./tools/plot_tps.py` (`lfmolith debug tps`) across 16K-token reasoning (`--think`) and multi-turn agentic exploration (`--tools read`):

![Long-Running Throughput](docs/tps/tps_plot_aa7fb7d.png)

## Layout

| File | Role |
|---|---|
| `src/gguf.c`, `src/gguf.h` | Bounds-checked GGUF v3 reader |
| `src/model.c`, `src/model.h` | Architecture config from tensor shapes, layout verification, weight binding & FP16 XMX repacking |
| `src/quant.c`, `src/quant.h` | FP16, Q4_0 / Q6_K / Q8_0 / Q8_K formats and scalar / AVX2 / AVX-VNNI dot kernels |
| `src/gpu.c`, `src/gpu.cl` | Intel Level Zero runtime & OpenCL C kernels (FP16 systolic XMX GEMM, fused Gate+Up+SiLU, ShortConv, RoPE, tiled FlashAttention) |
| `src/pool.c`, `src/pool.h` | Hybrid futex/spin fork-join worker thread pool |
| `src/ops.c`, `src/engine.c` | Forward pass, hybrid CPU/GPU dispatch, sessions, exact ShortConv + KV checkpoints, sampler (`src/engine.h`) |
| `src/tok.c`, `src/tok.h` | GPT-2 byte-level BPE tokenizer (`lfm2` pre-tokenizer + special tokens) |
| `src/tools.c`, `src/tools.h` | Read-only agentic tools (`read_file`, `glob_files`, `grep_files`) and `<tool_call>` parser |
| `src/streamer.h` | Streaming terminal Markdown, `<think>`, and tool-call renderer |
| `src/serve.c`, `src/serve.h` | OpenAI-compatible HTTP server (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) |
| `src/synth.c`, `src/synth.h` | Synthetic GGUF writer (`full` and `tiny` layouts for tests and benchmarks) |
| `tools/plot_tps.py` | Long-running `pp` & `tg` telemetry runner and Altair plot generator (`docs/tps/`) |
| `tests/` | Unit & oracle suites: layout, quant/pool, GGUF robustness, tokenizer, engine/GPU invariants, reference oracle, tools, streamer, HTTP server |

## Notes & License

* Vision/audio encoders are not included (text backbone only). See [docs/BENCH.md](docs/BENCH.md) and [docs/NOTES.md](docs/NOTES.md) for detailed benchmarks and architecture notes.
* Xenolith is MIT licensed (c) 2026 Simone Iacomino; no Xenolith source is copied here. The LFM3 weights have their own license (LFM Open License v1.0); check the model card.
