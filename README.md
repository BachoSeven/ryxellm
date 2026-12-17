# xellm

> [!NOTE]
> This project was vibe-coded over several months. It now ships with an extensive oracle-based test suite to verify numerical accuracy, though rough edges and bugs may still surface.
>
> It started as a from-scratch exploration inspired by [Xenolith](https://github.com/simoneiacomino/xenolith), targeting LiquidAI's LFM3 on a laptop with an Intel Core Ultra 7 255H and an Intel Arc 140T iGPU. I wanted to see how far a bespoke C + Intel Level Zero engine could be pushed—and how well modern coding models could build an iGPU inference engine from the ground up. Early on, the codebase diverged from Xenolith and grew to support a wider family of models (formerly `lfmolith`).

**xellm** is a standalone C inference engine built for **Intel Arc integrated GPUs and modern x86-64 laptops**. It runs quantized GGUF models directly—no `llama.cpp`, no SYCL runtime, and no Python stack required—supporting **LiquidAI LFM3 / LFM3-VL**, **Qwen3.5 (dense)** (plus **LightOnOCR-3-4B**), **Ternary Bonsai 2.5 27B**, **Gemma-4 (dense)**, **Inkling-2 Mini**, and **Qwen4-35B-A3B**.

Supported GGUF tensor types: `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `NVFP4`, `PTQ1_0`, and `BF16` for linear weights (plus `IQ4_NL` for MoE experts and Qwen4 PLE); `Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, and `PTQ1_0` for embeddings and output heads.

## Highlights

- **Standalone C, minimal dependencies** — Compiles into a single binary with standard system libraries and dynamic Intel Level Zero loading, with automatic CPU fallback when no GPU is present.
- **Hybrid CPU + Intel Arc execution** — Runs prompt processing and vision encoding on the Intel Arc iGPU while keeping low-latency token generation on the CPU over zero-copy shared memory.
- **Built-in speculative decoding** — Accelerates generation with embedded NextN MTP predictors, companion assistant models, DSpark drafters, and prompt-lookup n-gram drafting.
- **Interactive terminal chat (`xellm chat`)** — Streams live Markdown with collapsible thinking blocks, inline terminal image previews (Ghostty, Kitty, iTerm2, Sixel), persistent prefix KV caching, branching conversation history (`/undo`, `/tree`), and sandboxed workspace file tools with live word-level diffs and approval (`/diff`, `/approve`, `/discard`).
- **Document OCR (`xellm ocr`)** — Turns page images into structured Markdown using LightOnOCR-3-4B, with automatic figure cropping and inline terminal previews.
- **OpenAI-compatible server (`xellm serve`)** — Serves `/v1/models`, `/v1/chat/completions`, and `/v1/completions` with SSE streaming, reasoning output, vision inputs, and prefix caching.

## Benchmarks

Measured on **Intel Core Ultra 7 255H** + **Intel Arc 140T** against `llama.cpp` (Vulkan & SYCL). Full re-runs across the refreshed `xellm` suite are in progress; placeholder tables and figures below will be filled in as each model finishes.

### LiquidAI LFM3 / LFM3-VL
Hybrid short-convolution + attention backbone with LFM3-VL vision support and n-gram speculative decoding.

| Engine | `pp16` (tok/s) | `pp512` (tok/s) | `pp1024` (tok/s) | `tg` (tok/s) |
|---|---:|---:|---:|---:|
| **`xellm`** | — | — | — | — |
| `llama.cpp` (Vulkan) | — | — | — | — |
| `llama.cpp` (SYCL) | — | — | — | — |

![LFM3 benchmark placeholder](docs/placeholder.svg)

### Qwen3.5 (Dense) & LightOnOCR-3-4B
Dense hybrid Gated DeltaNet + attention models (up to 64 layers, e.g., `0.8B`–`27B`; MoE variants are not supported) with NextN MTP speculative decoding and GPU-accelerated OCR vision encoding.

| Engine | `pp16` (tok/s) | `pp512` (tok/s) | `pp1024` (tok/s) | `tg` (tok/s) | `tg` MTP (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`xellm`** | — | — | — | — | — |
| `llama.cpp` (Vulkan) | — | — | — | — | — |
| `llama.cpp` (SYCL) | — | — | — | — | — |

![Qwen3.5 benchmark placeholder](docs/placeholder.svg)

### Ternary Bonsai 2.5 27B
Ultra-compact 2-bit ternary model with embedded NextN MTP speculative decoding.

| Engine | `pp16` (tok/s) | `pp512` (tok/s) | `pp1024` (tok/s) | `tg` (tok/s) | `tg` MTP (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`xellm`** | — | — | — | — | — |

![Bonsai 2.5 27B benchmark placeholder](docs/placeholder.svg)

### Gemma-4 (Dense)
Dense sliding-window + global attention models (e.g., Gemma-4 12B) with companion Gemma-4 assistant MTP drafting.

| Engine | `pp16` (tok/s) | `pp512` (tok/s) | `pp1024` (tok/s) | `tg` (tok/s) | `tg` MTP (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`xellm`** | — | — | — | — | — |
| `llama.cpp` (Vulkan) | — | — | — | — | — |
| `llama.cpp` (SYCL) | — | — | — | — | — |

![Gemma-4 benchmark placeholder](docs/placeholder.svg)

### Inkling-2 Mini
Looped hybrid MoE architecture with DSpark speculative drafting.

| Engine | `pp16` (tok/s) | `pp512` (tok/s) | `pp1024` (tok/s) | `tg` (tok/s) | `tg` DSpark (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`xellm`** | — | — | — | — | — |
| `llama.cpp` (Vulkan) | — | — | — | — | — |
| `llama.cpp` (SYCL) | — | — | — | — | — |

![Inkling-2 Mini benchmark placeholder](docs/placeholder.svg)

### Qwen4-35B-A3B
Sparse-attention 256-expert MoE with embedded NextN MTP speculative decoding.

| Engine | `pp16` (tok/s) | `pp512` (tok/s) | `pp1024` (tok/s) | `tg` (tok/s) | `tg` MTP (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`xellm`** | — | — | — | — | — |
| `llama.cpp` (Vulkan) | — | — | — | — | — |
| `llama.cpp` (SYCL) | — | — | — | — | — |

![Qwen4-35B-A3B benchmark placeholder](docs/placeholder.svg)

## Quick Start

Install the `libpng` development headers (`libpng-dev` on Debian/Ubuntu) and build with `make` (add `bin/` to your `PATH` or install `bin/xellm` locally):

```sh
make
make check
```

Download any supported GGUF model (for example `LFM3-VL-2B`):

```sh
hf download LiquidAI/LFM3-VL-2B-GGUF LFM3-VL-2B-QAD-Q4_0.gguf \
  --local-dir ./models/liquidai-lfm3-vl-2b-gguf
```

### Everyday Commands

```sh
# Interactive chat with streaming Markdown, thinking blocks, and read-only file tools
xellm chat models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf --tools read

# Single-shot completion
xellm run models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf -p "Hello" -n 128

# Document OCR to Markdown (auto-detects adjacent mmproj)
xellm ocr models/prithivmlmods-lightonocr-3-4b-gguf/LightOnOCR-3-4B.Q8_0.gguf --image page.png > page.md

# OpenAI-compatible HTTP server on http://127.0.0.1:8080/v1
xellm serve models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf --port 8080

# Inspect a GGUF file or run prefill/decode benchmarks
xellm info models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf
xellm bench models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf --pp 512 --tg 128
```

Run `xellm <command> --help` for full options on any subcommand.

### OpenAI Server Example

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM3-VL-2B-QAD-Q4_0",
    "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
    "stream": true
  }'
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Execution model, module layout, and streaming pipeline
- [RESEARCH.md](RESEARCH.md) — Intent, hardware evidence, dead ends, and decisions log
- [TODO.md](TODO.md) — Current roadmap and open follow-ups

## Contributing

Pull requests are currently disabled, as I don't have enough time for reviews and prefer managing new features directly. For small fixes (~20 LoC), feel free to paste the suggested change in an Issue or Discussion—if I apply it, I'll reference the thread in the commit. Please use Issues or Discussions for bug reports, ideas, and feature proposals.

Feel free to fork and experiment with the project! Just don't expect long-term stability: this is an experimental playground, and I have plenty of strange ideas left to try.

## License

Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE). Model weights remain subject to their respective licenses.
