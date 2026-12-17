# xellm

> [!NOTE]
> This project was vibe-coded over several months. It now ships with an extensive oracle-based test suite to verify numerical accuracy, though rough edges and bugs may still surface.
>
> It started as a from-scratch exploration inspired by [Xenolith](https://github.com/simoneiacomino/xenolith), targeting LiquidAI's LFM3 on a laptop with an Intel Core Ultra 7 255H and an Intel Arc 140T iGPU. I wanted to see how far a bespoke C + Intel Level Zero engine could be pushed—and how well modern coding models could build an iGPU inference engine from the ground up. Early on, the codebase diverged from Xenolith and grew to support a wide family of modern models (formerly `lfmolith`).

**xellm** is a standalone C inference engine built for **Intel Arc integrated GPUs and modern x86-64 laptops**. It runs quantized LLMs and vision models directly from GGUF files—no `llama.cpp`, no SYCL runtime, and no Python stack required.

## Highlights

- **Standalone C, minimal dependencies** — Compiles into a single fast binary using only standard system libraries and dynamic Intel Level Zero loading, with automatic CPU fallback when no GPU is present.
- **Hybrid CPU + Intel Arc execution** — Runs prompt processing and vision encoding on the Intel Arc iGPU while keeping low-latency token generation on the CPU over zero-copy shared memory.
- **Built-in speculative decoding** — Accelerates generation with embedded NextN MTP predictors, companion assistant models, DSpark drafters, and prompt-lookup n-gram drafting.
- **Interactive terminal chat (`xellm chat`)** — Streams live Markdown with collapsible thinking blocks, inline terminal image previews (Ghostty, Kitty, iTerm2, Sixel), persistent prefix KV caching, branching conversation history (`/undo`, `/tree`), and sandboxed workspace file tools with live word-level diffs and approval (`/diff`, `/approve`, `/discard`).
- **Document OCR (`xellm ocr`)** — Turns page images into structured Markdown using LightOnOCR-3-4B, with automatic figure cropping and inline terminal previews.
- **OpenAI-compatible server (`xellm serve`)** — Serves `/v1/models`, `/v1/chat/completions`, and `/v1/completions` with SSE streaming, reasoning output, vision inputs, and prefix caching.

## Supported Models

| Model Family | Capabilities | Speculative / Multimodal |
|---|---|---|
| **LiquidAI LFM3 / LFM3-VL** | Hybrid short-convolution + attention | N-gram, LFM3-VL vision |
| **Qwen3.5 & LightOnOCR-3-4B** | Hybrid Gated DeltaNet + attention | NextN MTP, n-gram, OCR vision |
| **Ternary Bonsai 2.5 27B** | Ultra-compact 2-bit ternary weights | NextN MTP, n-gram |
| **Gemma-4 (12B / 26B-A4B)** | Dense & MoE sliding-window attention | Gemma-4 assistant MTP, n-gram |
| **Inkling-2 Mini** | Looped hybrid MoE architecture | DSpark, n-gram |
| **Qwen4-35B-A3B** | Sparse-attention 256-expert MoE | NextN MTP, n-gram |

## Benchmarks

![xellm benchmarks placeholder](docs/placeholder.svg)

Full head-to-head prefill, decode, and speculative benchmarks against `llama.cpp` (Vulkan & SYCL) on **Intel Core Ultra 7 255H + Intel Arc 140T** are being re-run across all supported models and will return here shortly. Earlier benchmark notes live in [`docs/bench/`](docs/bench/).

## Quick Start

Install the `libpng` development headers (`libpng-dev` on Debian/Ubuntu) and build with `make`:

```sh
make              # builds ./bin/xellm (enables Intel Level Zero GPU automatically when SDK is present)
make check        # runs the full C + Python verification suite (requires no model weights)
```

Download any supported GGUF model (for example `LFM3-VL-2B`):

```sh
hf download LiquidAI/LFM3-VL-2B-GGUF LFM3-VL-2B-QAD-Q4_0.gguf \
  --local-dir ./models/liquidai-lfm3-vl-2b-gguf
```

### Everyday Commands

```sh
# Interactive chat with streaming Markdown, thinking blocks, and read-only file tools
./bin/xellm chat  models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf --tools read

# Single-shot completion
./bin/xellm run   models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf -p "Hello" -n 128

# Document OCR to Markdown (auto-detects adjacent mmproj)
./bin/xellm ocr   models/prithivmlmods-lightonocr-3-4b-gguf/LightOnOCR-3-4B.Q8_0.gguf --image page.png > page.md

# OpenAI-compatible HTTP server on http://127.0.0.1:8080/v1
./bin/xellm serve models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf --port 8080

# Inspect a GGUF file or run prefill/decode benchmarks
./bin/xellm info  models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf
./bin/xellm bench models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf --pp 512 --tg 128
```

Run `./bin/xellm <command> --help` for full options on any subcommand.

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
- [RESEARCH.md](RESEARCH.md) — Hardware topology and kernel optimization notes
- [TODO.md](TODO.md) — Current roadmap and open follow-ups

## Contributing

Pull requests are currently disabled, as I don't have enough time for reviews and prefer managing new features directly. For small fixes (~20 LoC), feel free to paste the suggested change in an Issue or Discussion—if I apply it, I'll reference the thread in the commit. Please use Issues or Discussions for bug reports, ideas, and feature proposals.

Feel free to fork and experiment with the project! Just don't expect long-term stability: this is an experimental playground, and I have plenty of strange ideas left to try.

## Credits & License

Inspired by [Xenolith](https://github.com/simoneiacomino/xenolith) (MIT, (c) 2026 Simone Iacomino); no Xenolith source is copied here. Model weights remain subject to their respective licenses.
