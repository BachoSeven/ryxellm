# xellm

**xellm** runs quantized GGUF language and vision models locally on modern x86-64 Linux laptops. It uses the CPU for low-latency token generation and can offload prompt processing and image encoding to an Intel integrated GPU. The standalone C engine needs no Python runtime, SYCL, or llama.cpp.

Chat in the terminal, transcribe a scanned page to Markdown, or connect an OpenAI-compatible client to a local server.

## Quick start

Install a C compiler, GNU Make, Python 3 for build-time code generation, and the readline and libpng development headers. On Debian or Ubuntu, start with a CPU build.

```sh
sudo apt install build-essential python3 libreadline-dev libpng-dev
make -j GPU=0
export PATH="$PWD/bin:$PATH"
xellm doctor
```

For Intel GPU support, install the Level Zero headers, loader and compute runtime, plus Intel's `ocloc` compiler. Run `make -j` with GNU Make 4.3 or newer. The build detects the SDK automatically. A GPU build needs the Level Zero loader at startup and can fall back to CPU execution when no compatible device is present. Use `xellm --version` to check the revision and build mode.

Download the text weights with the Hugging Face CLI (`hf`), or set `MODEL` to a supported local GGUF file.

```sh
dir=models/liquidai-lfm3-vl-2b-gguf
hf download LiquidAI/LFM3-VL-2B-GGUF LFM3-VL-2B-QAD-Q4_0.gguf --local-dir "$dir"
MODEL="$dir/LFM3-VL-2B-QAD-Q4_0.gguf"
xellm chat "$MODEL"
```

Here’s a short session with LFM3-VL-2B using a piped prompt.

```console
$ echo 'Write a haiku about running a language model offline. Give only the poem.' | xellm chat "$MODEL" --no-think --temp 0 --no-kv-cache
No internet, no wait,
tokens glide in quiet bits,
model runs dark and fast.
```

## Supported models

| Family | Image input | Speculative decoding |
|---|---|---|
| LiquidAI LFM2 / LFM3 | LFM3-VL with matching projector | Prompt lookup |
| Qwen3.5 dense, up to 64 layers | With a compatible vision projector | Embedded NextN when available |
| LightOnOCR-3-4B | Page images | — |
| Ternary Bonsai 2.5 27B | — | Embedded NextN |
| Gemma-4 dense | — | Companion assistant |
| Inkling-2 Mini | — | DSpark drafter |
| Qwen4-35B-A3B | — | Embedded NextN |

Speculative decoding lets a smaller predictor or a repeated part of the prompt propose several tokens for the main model to verify together. The available methods depend on the weights and any companion files.

<details>
<summary>Supported GGUF tensor types</summary>

`Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `NVFP4`, `PTQ1_0`, and `BF16` for linear weights (plus `IQ4_NL` for MoE experts and Qwen4 PLE); `Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, and `PTQ1_0` for embeddings and output heads.

</details>

## Benchmarks

Updated comparisons with llama.cpp on the Core Ultra 7 255H and Arc 140T are pending. [Historical measurements](docs/bench/) include the revision and hardware context where available. To measure prompt processing and token generation on your own machine, run the benchmark with a warm page cache.

```sh
flock /tmp/xellm-bench.lock xellm bench "$MODEL" --pp 512 --tg 128 --reps 3
```

## Everyday commands

Interactive chat streams Markdown and supports collapsible reasoning, inline images, branching history (`/undo`, `/tree`), and persistent prompt caching. Enable read-only workspace tools with `--tools read`. With write tools enabled, use `/diff`, `/approve`, and `/discard` to review proposed edits.

```sh
xellm chat "$MODEL" --tools read
xellm info "$MODEL"
xellm run "$MODEL" -p "The first person to walk on the Moon was" -n 32
```

For image input, place the matching multimodal projector (`mmproj`) beside the model. LightOnOCR can extract Markdown and crop figures from a page image.

```sh
hf download LiquidAI/LFM3-VL-2B-GGUF mmproj-LFM3-VL-2B-Q8_0.gguf --local-dir "$dir"
xellm chat "$MODEL" "$dir/mmproj-LFM3-VL-2B-Q8_0.gguf"
xellm ocr models/prithivmlmods-lightonocr-3-4b-gguf/LightOnOCR-3-4B.Q8_0.gguf --image page.png > page.md
```

Run `xellm <command> --help` for command-specific options.

### OpenAI-compatible server

Start the server with `xellm serve "$MODEL" --port 8080`. It exposes `/v1/models`, `/v1/completions`, and `/v1/chat/completions` with streaming, reasoning output, vision inputs, and prefix caching. From another terminal, try the following request.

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

- [Architecture](ARCHITECTURE.md) covers the execution model, module boundaries, and streaming pipeline.
- [Developer guides and measurements](docs/README.md) include an inference walkthrough and a guide to adding a model.
- [Research log](RESEARCH.md) records hardware constraints, experiments, and decisions.
- [Roadmap](TODO.md) tracks open work.

## About

xellm started as `lfmolith`, a from-scratch experiment inspired by [Xenolith](https://github.com/simoneiacomino/xenolith). I wanted to see how far I could push LFM3 on my Intel Core Ultra 7 255H laptop with Arc 140T graphics, and how much of an inference engine I could build with coding models. The project has since grown to support several model families. It remains experimental, with numerical checks against reference implementations.

## Contributing

Pull requests are currently disabled, as I don't have enough time for reviews and prefer managing new features directly. For small fixes (~20 LoC), feel free to paste the suggested change in an Issue or Discussion—if I apply it, I'll reference the thread in the commit. Please use Issues or Discussions for bug reports, ideas, and feature proposals.

Feel free to fork and experiment with the project! Just don't expect long-term stability: this is an experimental playground, and I have plenty of strange ideas left to try.

## License

Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE). Model weights remain subject to their respective licenses.
