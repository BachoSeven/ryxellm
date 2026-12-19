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

Chat caches reusable prompt prefixes on disk by default. Here’s a short session with LFM3-VL-2B using a piped prompt.

```console
$ echo 'Write a haiku about running a language model offline. Give only the poem.' | xellm chat "$MODEL" --no-think --temp 0
No internet, no wait,
tokens glide in quiet bits,
model runs dark and fast.
```

## Supported models

**Every supported model can use n-gram drafting for text generation in `chat` and `run`.** It needs no extra weights. The last column lists the additional predictors available with particular models.

| Family | Image input | Additional predictor |
|---|---|---|
| LiquidAI LFM2 / LFM3 | LFM3-VL with matching projector | — |
| Qwen3.5 dense, up to 64 layers | With a compatible vision projector | Embedded NextN when available |
| LightOnOCR-3-4B | Page images | — |
| Ternary Bonsai 2.5 27B | — | Embedded NextN |
| Gemma-4 dense | — | Companion assistant |
| Inkling-2 Mini | — | DSpark drafter |
| Qwen4-35B-A3B | — | Embedded NextN |

### Speculative decoding

A drafter proposes several tokens for the main model to verify in one pass. **N-gram lookup** finds an earlier occurrence of the most recent sequence of tokens and proposes what followed it. It can reuse text from the prompt or from the answer so far. For example, when a function call repeats, the previous call’s arguments become candidates for verification.

```sh
xellm chat "$MODEL" --ngram                 # Use token history alone
xellm chat "$MODEL" --spec --display-spec   # Combine available methods and highlight accepted tokens
```

Drafting is opt-in. In `chat` and `run`, `--spec` enables n-gram lookup alongside a compatible DSpark drafter or multi-token prediction (MTP) head. **Lookup gets the first try.** If it finds no match, the runner tries the enabled predictors in order, DSpark then MTP. The first method to propose tokens supplies that step’s draft. If none does, the model generates one token normally.

Use `--ngram --mtp` or `--ngram --dspark` to choose the combination explicitly. In chat, `/ngram`, `/mtp` and `/dspark` toggle individual methods during a session. N-gram lookup is specific to `chat` and text `run` requests. The HTTP server supports DSpark or MTP, and the dedicated OCR command uses its own generation path.

<details>
<summary>Supported GGUF tensor types</summary>

`Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `NVFP4`, `PTQ1_0`, and `BF16` for linear weights (plus `IQ4_NL` for MoE experts and Qwen4 PLE); `Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, and `PTQ1_0` for embeddings and output heads.

</details>

## Benchmarks

These **historical runs** use the former project name, `lfmolith`. Each row links to its recorded generation rate in tokens per second. The models, output lengths and revisions differ across rows. Updated comparisons on the Core Ultra 7 255H and Arc 140T are pending.

| Model | Weights | Output tokens | Standard (tok/s) | With predictor (tok/s) |
|---|---|---:|---:|---:|
| LFM3-1.7B | QAD-Q4_0 | 1,024 | [79.93](docs/bench/20261120_0026_tg1024_summary_lfmolith_c3193e0.csv) | — |
| Qwen3.5-9B | Q4_0 | 1,024 | [17.80](docs/bench/20261120_0026_tg1024_summary_lfmolith_c3193e0.csv) | [21.67 MTP](docs/bench/20261120_0026_tg1024_summary_lfmolith-mtp_c3193e0.csv) |
| Gemma-4-12B | QAT UD-Q4_K_XL | 1,024 | — | [23.84 MTP](docs/bench/20261123_1340_tg1024_summary_lfmolith-mtp_0c54e14.csv) |
| Bonsai-2.5-27B | PTQ1_0 | 1,024 | — | [24.73 MTP](docs/bench/20261128_2145_tg1024_summary_lfmolith-mtp_ee4ea33.csv) |
| Inkling-2 Mini | UD-Q4_K_XL | 256 | [14.29](docs/bench/20261202_0241_tg256_summary_lfmolith_7749f94.csv) | [7.74 DSpark](docs/bench/20261202_0241_tg256_summary_lfmolith-dspark_7749f94.csv) |
| Qwen4-35B-A3B | UD-IQ4_XS | 256 | [23.09](docs/bench/20261208_0028_tg256_summary_lfmolith_9ca8639.csv) | [22.71 MTP](docs/bench/20261208_0028_tg256_summary_lfmolith-mtp_9ca8639.csv) |

Paired results use the same engine revision. A dash means no matching measurement is shown. Drafting helped Qwen3.5 on this workload, while Inkling-2 Mini and Qwen4 were faster with standard decoding.

### Generation speed over time

<details open>
<summary><strong>LFM3-1.7B</strong> · Standard decoding against llama.cpp Vulkan and SYCL</summary>

![LFM3 generation rates over 1,024 tokens for lfmolith, Vulkan and SYCL](docs/bench/20261120_0026_tg1024_compare_LFM3-1.7B_Q4_0_lfmolith-c3193e0_llama-vulkan-f2f85fb3_llama-sycl-f2f85fb3.png)

</details>

<details>
<summary><strong>Qwen3.5-9B</strong> · MTP across three backends</summary>

![Qwen3.5 generation with MTP over 1,024 tokens](docs/bench/20261120_0026_tg1024_compare_Qwen3.5-9B-Q4_0_lfmolith-mtp-c3193e0_llama-vulkan-mtp-f2f85fb3_llama-sycl-mtp-f2f85fb3.png)

</details>

<details>
<summary><strong>Gemma-4-12B</strong> · Assistant drafting across three backends</summary>

![Gemma-4 generation with an assistant model over 1,024 tokens](docs/bench/20261123_1340_tg1024_compare_gemma-4-12B_QAT_UD-Q4_K_XL_lfmolith-mtp-0c54e14_llama-vulkan-mtp-f2f85fb3_llama-sycl-mtp-f2f85fb3.png)

</details>

<details>
<summary><strong>Bonsai-2.5-27B</strong> · Embedded NextN</summary>

![Bonsai generation with NextN over 1,024 tokens](docs/bench/20261128_2145_tg1024_compare_Bonsai-2.5-27B_lfmolith-mtp-ee4ea33.png)

[Prompt processing by input length](docs/bench/20261128_2145_pp_compare_Bonsai-2.5-27B_lfmolith-ee4ea33.png)

</details>

<details>
<summary><strong>Inkling-2 Mini</strong> · Standard decoding and DSpark</summary>

![Inkling-2 Mini with and without DSpark over 256 tokens](docs/bench/inkling2_mini_q4kxl_compare_tg_dspark.png)

[Prompt processing by input length](docs/bench/inkling2_mini_q4kxl_compare_pp.png)

</details>

<details>
<summary><strong>Qwen4-35B-A3B</strong> · Standard decoding and MTP</summary>

![Qwen4 with and without MTP over 256 tokens](docs/bench/qwen4_35b_a3b_compare_tg_mtp.png)

[Prompt processing by input length](docs/bench/qwen4_35b_a3b_compare_pp.png)

</details>

[Compare prompt processing for LFM3, Qwen3.5 and Gemma-4](docs/bench/20261119_1923_pp_compare_lfmolith-2b2a473_llama-vulkan-f2f85fb3_llama-sycl-f2f85fb3.png) · [All plots and CSVs](docs/bench/)

To measure prompt processing and standard generation on your machine, run three repetitions and report the median.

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
