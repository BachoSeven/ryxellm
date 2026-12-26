> [!NOTE]
> <img src="docs/logo.svg" alt="Xellm" width="360" align="right">
> I started this project as a personal experiment, I was inspired by [Xenolith](https://github.com/simoneiacomino/xenolith) and wanted to see if I could use it as a base for a custom inference engine specialized for LiquidAI's LFM3 on my Intel Core Ultra 7 255H laptop with an iGPU (Arc 140T). I wanted to see how far I could push this custom C and Intel Level Zero engine, and how far I could push it on my iGPU. This was a reasonable success as we now get from the ~33–40 tokens/sec of llama.cpp to ~80 tokens/sec on LFM3-1.7B, I also wanted to start from a decent small model to iterate faster.
>
> The project has diverged from _Xenolith_ very early on and has now grew beyond LFM3, recently I renamed it from `lfmolith` to `xellm`[^name]. By the way I've been working on this since late October 2026 (so this isn't a weekend hack) and I've continued to polish and improve it since then. Now this supports a variety of models, quantizations and has a nice small integrated harness to safely test out models.
>
> This will mostly be a personal project and testbed for various ideas I want to try, but I welcome contributions and feedback. If you want to contribute, please open an issue or discussion first so we can discuss the changes before you send a PR.

[^name]: This is just random lore, the old name of this project was `lfmolith`, inspired by `xenolith`. I recently changed it to `xellm` to accomodate for the support for more models. This was just the nicest short name I could come up with (as this project will target running models on intel chips). I also like this name as this sounds similar enough to [`xilem`](https://github.com/linebender/xilem), another random project I really liked from a while back (even if sadly _xellm_ isn't written in Rust but I wanted to keep this minimal and all intel libs are C anyway)

**xellm** is a standalone C inference engine for Intel Arc integrated GPUs and modern x86-64 Linux laptops. It runs quantized GGUF models directly, using the CPU for token generation and optionally the GPU for prompt processing and image encoding.

It is built and tuned specifically for my **Intel Core Ultra 7 255H (Arrow Lake-H) + Arc 140T iGPU** laptop (`AVX2`/`AVX-VNNI` CPU + Intel Level Zero XMX GPU) but it should also run decently on other x86-64 Linux machines:

- **Intel Core Ultra laptops & Arc GPUs** (Meteor Lake, Arrow Lake, Lunar Lake, and discrete Arc) via Level Zero OpenCL kernels; optional native `ngen` kernels are currently enabled for Arc 140T.

- **Any AVX2-capable x86-64 CPU** (Intel Core, AMD Ryzen) in CPU-only mode (`make GPU=0` or automatic fallback when no compatible Intel GPU is present).

The same binary provides streaming terminal chat, workspace file tools with edit approval, image input, document OCR and an OpenAI-compatible server. Supported families include LiquidAI LFM2 and LFM3, dense Qwen3.5 and Gemma-4, LightOnOCR, Ternary Bonsai, Inkling-2 Mini and Qwen4.

## Features

- **Inference:** Load supported GGUF models directly. Run token generation on an AVX2 CPU, with optional Intel Arc acceleration for prompt processing and image encoding; the build can also run CPU-only. See [model and hardware support](#model-and-hardware-reference).
- **Chat and model downloads:** Choose from the built-in model catalog or a Hugging Face repository, download model files, and use cached files offline. In chat, let the model inspect workspace files, then review and approve any proposed edits before they are applied. See [model selection](#pick-a-model) and [terminal chat](#terminal-chat--harness).
- **Vision and OCR:** In chat with a supported vision model, press Ctrl+V to stage an image from the clipboard or provide an image file. Run LightOnOCR to turn scanned pages into Markdown. See [images and scanned pages](#images-and-scanned-pages).
- **OpenAI-compatible server:** Serve chat and completion endpoints with streaming, reasoning output, vision inputs, and prompt-prefix caching. See [local server](#local-server).
- **Memory and speculative decoding:** Reuse prompt prefixes from a persistent disk cache, reduce KV-cache memory with optional TurboQuant, or explore experimental conversation branches. Speculative decoding can use n-gram lookup and supported model-specific MTP or DSpark drafters. See [memory and caching](#memory-and-caching) and [speculative decoding](#speculative-decoding).
- **Performance:** The following tok/s measurements were recorded on an Intel Core Ultra 7 255H with Arc 140T, comparing xellm with llama.cpp Vulkan and SYCL. Results depend on the model and workload; see the full [benchmarks](#benchmarks).
  - **GPU prompt processing (1,024-token prompt):** xellm measures 149–2,462 tok/s across the tested models. It is about 1.7–9.5× llama.cpp Vulkan and faster than llama.cpp SYCL on all six tested models.
  - **Standard token generation (CPU):** On LFM3-1.7B, xellm reaches 80.4 tok/s versus 33.2–40.1 for llama.cpp. On Inkling-2 Mini it reaches 19.8 versus 6.2–9.3, on Qwen3.5-9B 18.3 versus 10.4–11.2, and on Gemma-4-12B 13.4 versus 6.4–7.1.
  - **Speculative token generation:** With MTP, xellm reaches 23.5 tok/s on Qwen3.5-9B versus 17.9–19.2 for llama.cpp, 18.6 on Gemma-4-12B versus 15.9–17.3, 22.9 on Bonsai-2.5-27B, and 24.5 on Qwen4-35B-A3B. Qwen3.5, Gemma, and Bonsai rates are over 1,024 generated tokens; Qwen4 rates are over 256.

[Quick start](#quick-start) · [Terminal harness](#terminal-chat--harness) · [Benchmarks](#benchmarks) · [Local server](#local-server) · [Memory and caching](#memory-and-caching) · [Speculative decoding](#speculative-decoding)

## Quick start

Install a C compiler, GNU Make, Python 3 for build-time code generation, and the readline and libpng development headers. Include OpenSSL development headers and CA certificates for built-in Hugging Face downloads. Install the packages for your distribution:

```sh
# Debian or Ubuntu
sudo apt install build-essential python3 libreadline-dev libpng-dev libssl-dev ca-certificates
```

```sh
# Arch Linux
sudo pacman -S --needed base-devel python readline libpng openssl ca-certificates
```

```sh
# Fedora
sudo dnf install gcc make python3 readline-devel libpng-devel openssl-devel ca-certificates
```

```sh
make -j"$(nproc)"
```

Link the executable into `~/.local/bin`:

```sh
mkdir -p ~/.local/bin
ln -srf ./bin/xellm ~/.local/bin/
# Add ~/.local/bin to your PATH if it isn't already.

xellm doctor
xellm chat
```

In a terminal, `xellm chat` opens a model picker. Models and quantizations already downloaded in the Hugging Face cache appear first, marked **Downloaded**. Use `xellm chat --offline` to restrict selection to cached files.

To skip the picker or pipe in a prompt, give `chat` a local GGUF path or a Hugging Face repository. The first run downloads the recommended weights for this model. Later runs reuse them from disk.

```sh
xellm chat LiquidAI/LFM3-1.7B-GGUF:QAD-Q4_0 # or ./path/to/model.gguf
```

You can also pipe a question straight into chat. There is a `--spec` option that enables the supported speculative decoding methods along with n-gram lookup.

```console
$ echo 'Write a haiku about running a language model offline. Give only the poem.' | xellm chat <model> --no-think --temp 0
No internet, no wait,
tokens glide in quiet bits,
model runs dark and fast.
```

### Pick a model

Use `xellm download` for the same picker without starting a chat. Choose a model, quantization and optional files. Typing filters the built-in catalog immediately. Pause after two or more characters to see matching Hugging Face repositories in the same list. Use `--offline` to keep searches local. Press **q** during transfer to pause and exit. The command printed on exit resumes from the saved bytes.

```sh
xellm download
xellm download --with-vision --dry-run <model>
xellm chat --spec unsloth/gemma-4-12B-it-qat-GGUF
```

An existing path always wins. A missing path ending in `.gguf` stays a local file error. Use `--hf-model` (or `--hf`) to select a repo explicitly and append `:QUANT` to pick a particular variant. For example, `xellm chat --hf LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M` selects Q4_K_M.

| When you use                        | xellm selects                                                                  |
| ----------------------------------- | ------------------------------------------------------------------------------ |
| `--spec`                            | The model's available drafter alongside n-gram lookup                          |
| `--mtp` or `--dspark`               | The requested drafter from the same repo. Embedded MTP needs no extra download |
| `--image`, `ocr` or `--with-vision` | The matching vision projector                                                  |
| `--hf-draft` or `--hf-mmproj`       | Your chosen drafter or projector source instead of automatic selection         |

Public, ungated models need no login. Set `HF_TOKEN` for restricted repositories you can access. Use `--offline` to require cached files. The default cache is `~/.cache/huggingface/hub`, configurable with `HF_HUB_CACHE`. See the [download guide](docs/plan/HF_DOWNLOAD_PLAN.md) for revisions, compatibility and cache details.

## Terminal chat & harness

Chat shows a RAM vs. disk-mmap weight breakdown on load, streams Markdown, supports collapsible reasoning (`Ctrl+O` cycles compact/standard/full views), and reuses prompt prefixes across sessions. Use `/help` to see the commands available for your model, `/undo` to retry a turn, and `/quit` to leave.

https://github.com/user-attachments/assets/642fbe33-9026-4875-8460-9a6eb2bd548f

<p align="center"><em>Procedurally rendered from a real <code>1.0×</code> PTY session (<code>tools/record_tui.py</code> + <code>tools/render_cast.py</code>) for reproducibility, backed by real <code>Qwen4-35B-A3B</code> (<code>UD-IQ4_XS</code>) with vision, <code>--spec</code> (MTP + n-gram), and workspace tools.</em></p>

### Workspace tools

```sh
xellm chat <model> --tools read
xellm chat <model> --tools read,write
```

Read tools let the model search the workspace and inspect files. With write tools enabled, edits stay pending until you review them. Use `/diff` to preview changes, `/approve` to apply them, or `/discard` to drop them. This is useful to safely try out code edits even by smaller models that are not very smart.

### Images and scanned pages

For vision models (LFM3-VL, Qwen3.5, Qwen4, Gemma-4, and Inkling-2 Mini), pass `--with-vision` to download the matching image projector alongside the text weights (or place the `mmproj` GGUF beside the model for auto-detection). In chat, press **Ctrl+V** to stage an image from the clipboard, or use `/image photo.jpg` or `/image clipboard`, then ask a question.

```sh
xellm chat <model> --with-vision
```

For optical character recognition (OCR), use LightOnOCR with its own projector in the same directory. This command writes a page of Markdown.

```sh
xellm ocr prithivMLmods/LightOnOCR-3-4B-GGUF --image page.png > page.md
```

The script [`tools/refine_ocr_layout.py`](tools/refine_ocr_layout.py) uses the original page and OCR Markdown to adjust bounding boxes without running the model again. The `edges` and `layout` methods are still a work in progress[^ocr-spec]. To compare the original boxes with the adjusted ones side by side, run the script with a new output directory.

[^ocr-spec]: An advanced experiment would be speculative OCR decoding guided by the `(x, y)` coordinates suggested by the OpenCV-based step.

```sh
uv run tools/refine_ocr_layout.py page.png page.md --method layout --output-dir page-refined
```

### Experimental conversation branching

Start `xellm chat <model> --tools read,memtree` to let the model checkpoint a conversation, revisit an earlier turn and explore another branch. Use `/tree` to inspect the branches. Ordinary chat already supports `/undo` without enabling these tools.

<details>
<summary><strong>CLI options reference (<code>xellm chat</code>)</strong></summary>

Boolean flags support paired `--flag` / `--no-flag` (and `--flag=true|false`) forms. Run `xellm <command> --help` for subcommand-specific flags (`run`, `serve`, `ocr`, `download`, `bench`).

#### Vision & images

Passing `--image` or `--with-vision` automatically resolves the matching vision projector (`mmproj`) from the model's directory or Hugging Face repo (overridable with `--mmproj` or `--hf-mmproj`). Before encoding, `--image-max-size` scales larger images down to fit inside an `N×N` bounding box while preserving aspect ratio (never upscaling): the default is `512` in `chat`/`run`/`serve` to keep vision token count and encode latency low, and `2048` in `ocr` to preserve fine text; pass `none` or `0` to disable resizing.

| Option | Default | Description |
| --- | --- | --- |
| `--with-vision` | off | Download/include the matching vision projector from Hub |
| `--mmproj FILE` | auto | Local vision encoder GGUF (auto-detected next to model if omitted) |
| `--image FILE` | — | Attach an image file at startup (repeatable in `chat`/`run`) |
| `--image-max-size N\|none` | `512` (`2048` in `ocr`) | Resize images to fit `N×N` preserving aspect ratio (`none`/`0` disables) |

#### Chat, tools & reasoning

`--tools` accepts a comma-separated list of `read`, `write` (staged edits reviewed via `/diff`, `/approve`, `/discard`), and `memtree` (branching checkpoints via `/tree`). `--display` sets the initial verbosity (also cycled live with `Ctrl+O`). `--think` is a unified shorthand that accepts `off`, `on`/`unlimited`, an effort level (`minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `0%`–`100%`), or a token budget (e.g. `512`, `2k`).

| Option | Default | Description |
| --- | --- | --- |
| `-s`, `--system TEXT` | — | Prepend a custom system prompt |
| `--tools MODES` | off | Enable workspace tools: `read`, `write`, `memtree` (comma-separated) |
| `--memtree-mode MODE` | `normal` | Memory tree policy: `normal`, `task`, `compact`, `explore` |
| `--memtree-max-ctx N\|Nk\|off` | `off` | Force rewind compaction once context reaches `N` tokens |
| `--display MODE` | `standard` | Tool/thinking display density: `compact`, `standard`, `full` |
| `--think [VAL]` / `--no-think` | model default | Toggle reasoning or set effort / token budget |
| `--reasoning-effort LEVEL` | model default | Set reasoning effort (`off\|minimal\|low\|medium\|high\|xhigh\|max\|0%..100%`) |
| `--reasoning-budget N` | `-1` | Max thinking tokens per reasoning block (`-1` = unlimited, `0` = off) |
| `--raw` | off | Stream raw model tokens without Markdown rendering or `<think>` extraction |

#### Speculative decoding

`--spec` is a convenience umbrella that implies `--ngram`, `--mtp`, and `--dspark` together and enables automatic companion-drafter discovery (local `mtp-*.gguf` / `dspark-*.gguf` or matching Hub extras). At runtime, n-gram prompt lookup tries first, followed by DSpark, then MTP. Passing `--mtp-path` or `--dspark-path` automatically enables `--mtp` or `--dspark`, respectively; `--no-spec` disables all three.

| Option | Default | Description |
| --- | --- | --- |
| `--spec` | off | Enable all available speculative methods (`--ngram` + `--mtp` + `--dspark`) |
| `--ngram` | off | Prompt-lookup n-gram drafting from token history (works on any model) |
| `--ngram-n INT` | `max(4, 2×K)` | N-gram match length (`K` = active drafter limit) |
| `--ngram-draft INT` | `max(4, ⌊1.5×K⌋)` | Max n-gram draft tokens per step (capped at 15) |
| `--mtp` | off | Enable Multi-Token Prediction (embedded NextN or companion `mtp-*.gguf`) |
| `--mtp-path FILE` | auto | Explicit companion MTP GGUF (implies `--mtp`) |
| `--mtp-draft INT` | `0` (model default) | Max MTP draft tokens per step |
| `--mtp-p-min FLOAT` | `-1` (auto) | Minimum top-1 probability to continue MTP drafting |
| `--dspark` | off | Enable DSpark DFlash drafting (auto-discovers `dspark-*.gguf`) |
| `--dspark-path FILE` | auto | Explicit companion DSpark GGUF (implies `--dspark`) |
| `--dspark-draft INT` | `0` (model default) | Max DSpark draft tokens per step |
| `--display-spec` | off | Highlight accepted speculative tokens in terminal output |

#### Sampling

Sampling options default to `inherit`, which uses the model's GGUF metadata / recommended presets. Pass `off` to disable an individual cutoff (`--temp off` or `--temp 0` selects deterministic greedy argmax).

| Option | Default | Description |
| --- | --- | --- |
| `--temp inherit\|off\|FLOAT` | `inherit` | Sampling temperature (`off`/`0` = greedy argmax) |
| `--top-k inherit\|off\|INT` | `inherit` | Top-K cutoff (`off`/`0` = disabled) |
| `--top-p inherit\|off\|FLOAT` | `inherit` | Nucleus Top-P cumulative probability (`off`/`1.0` = disabled) |
| `--min-p inherit\|off\|FLOAT` | `inherit` | Min-P probability threshold (`off`/`0.0` = disabled) |
| `--repeat-penalty inherit\|off\|FLOAT` | `inherit` | Repetition penalty (`off`/`1.0` = disabled) |
| `--repeat-last-n inherit\|off\|INT` | `inherit` | Window of recent tokens to penalize (`off`/`0` = disabled) |
| `--seed UINT64` | `1` | RNG seed for stochastic sampling |

#### Engine, GPU & KV cache

By default, xellm pins worker threads to the CPU's fast cores (`-t 0 --pin`) for token generation and dispatches prompt-processing batches of at least `--gpu-min-n` tokens to the Intel Arc GPU (`--gpu --act-f16`). MoE models automatically choose whether to pre-repack expert weights into RAM/USM (`--repack-exps auto`). Attention KV defaults to FP16 (`--kv-f16`) with persistent on-disk prefix caching enabled in `chat`/`serve`; switch to `--kv-tq4` for 4-bit TurboQuant compression (~3.9× smaller KV).

| Option | Default | Description |
| --- | --- | --- |
| `--ctx inherit\|TOKENS` | `inherit` | Maximum context length |
| `-t THREADS` | `0` (auto) | CPU worker threads (`0` = auto fast cores) |
| `--batch TOKENS` | `0` (auto) | Prefill micro-batch chunk size (alias: `--chunk-size`) |
| `--pin` | on | Pin worker threads to logical CPUs |
| `--cpu-list LIST` | auto | Pin workers to explicit CPU IDs/ranges (e.g. `0-5,6,10`) |
| `--gpu` | on | Intel Level Zero XMX GPU acceleration for prompt processing & vision |
| `--gpu-min-n N` | `4` | Minimum batch size for automatic GPU dispatch (`CLI > XELLM_GPU_MIN_N > 4`) |
| `--gpu-head` | off | Experimental GPU output projection head |
| `--gpu-tg` | off | Experimental GPU `n=1` MoE GEMV offload |
| `--repack-exps [auto\|off\|core\|all]` | `auto` | Pre-repack MoE expert weights into RAM/USM |
| `--kv-f16` | on | Store attention KV cache in FP16 |
| `--kv-tq4` | off | Store attention KV cache in 4-bit TurboQuant (FWHT + Lloyd-Max) |
| `--kv-cache` | on (`chat`/`serve`) | Persistent on-disk prefix-trie KV cache (`off` by default in `run`) |
| `--kv-cache-dir PATH` | `$XDG_CACHE_HOME/xellm/kv` | Directory for persistent prefix cache |
| `--kv-cache-max SIZE` | `1G` (persisted) | Disk budget per cache directory (`0` disables caching for this run) |
| `--fp16` | off | Use unquantized float CPU activations instead of Q8 |
| `--act-f16` | on | GPU XMX FP16 activations with on-the-fly weight dequant |
| `--act-q8` | off | GPU XMX INT8 (`Q8_0`) DPAS activations |
| `--act-f32` | off | GPU XMX split-FP16 F32 activations |

#### Hugging Face Hub & offline mode

Positional `OWNER/REPO[:QUANT]` arguments resolve against Hugging Face when no matching local path exists; `--hf-model` (`--hf`) forces Hub lookup. `--hf-draft` and `--hf-mmproj` override the companion repos otherwise inferred by `--spec`, `--mtp`, `--dspark`, `--image`, or `--with-vision`.

| Option | Default | Description |
| --- | --- | --- |
| `--hf-model`, `--hf REPO[:QUANT]` | — | Force Hub repo lookup and optional quantization variant |
| `--hf-draft REPO[:QUANT]` | auto | Override Hub repo for MTP or DSpark drafter |
| `--hf-mmproj REPO[:QUANT]` | auto | Override Hub repo for vision projector |
| `--hf-file PATH` | auto | Exact GGUF filename inside the Hub repository |
| `--revision REV` | `main` | Hub branch, tag, or commit |
| `--offline` | off | Use cached Hugging Face files only (no network access) |

</details>

## Benchmarks

Measured on an Intel Core Ultra 7 255H laptop with Arc 140T integrated graphics (`xellm` TG at `33f4b57`, `xellm` PP from the latest `ngen`/`q4-pp` sweep, vs `llama.cpp` `15dd330d` Vulkan and SYCL). **Standard** decodes one token per step. **With speculation** uses multi-token prediction (MTP) or a DSpark drafter to propose several tokens at once. Each speed links to its recorded CSV.

| Model                                       | Output tokens |                                          PP1024 (tok/s) |                                                Standard TG (tok/s) |                                                   With speculation (tok/s) |
| ------------------------------------------- | ------------: | ------------------------------------------------------: | -----------------------------------------------------------------: | -------------------------------------------------------------------------: |
| unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS        |           256 |    [409.22](docs/bench/20261220_2112_pp_xellm_ngen.csv) |  [23.59](docs/bench/20261220_1502_tg256_summary_xellm_33f4b57.csv) |  [24.48 MTP](docs/bench/20261220_1502_tg256_summary_xellm-mtp_33f4b57.csv) |
| prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PTQ1_0 |         1,024 | [242.11](docs/bench/20261225_1306_pp_xellm_bfe38ca.csv) | [12.43](docs/bench/20261220_1502_tg1024_summary_xellm_33f4b57.csv) | [22.89 MTP](docs/bench/20261220_1502_tg1024_summary_xellm-mtp_33f4b57.csv) |
| ggml-org/Inkling-2-Mini-GGUF:IQ4_NL         |           256 | [148.87](docs/bench/20261225_1306_pp_xellm_bfe38ca.csv) |  [19.84](docs/bench/20261225_1306_tg256_summary_xellm_bfe38ca.csv) |                                                                          — |
| LiquidAI/LFM3-1.7B-GGUF:QAD-Q4_0            |         1,024 |  [2,461.77](docs/bench/20261220_2112_pp_xellm_ngen.csv) | [80.40](docs/bench/20261220_1502_tg1024_summary_xellm_33f4b57.csv) |                                                                          — |
| unsloth/gemma-4-12B-it-qat-GGUF:UD-Q4_K_XL  |         1,024 |    [336.08](docs/bench/20261220_2112_pp_xellm_ngen.csv) | [13.43](docs/bench/20261220_1502_tg1024_summary_xellm_33f4b57.csv) | [18.60 MTP](docs/bench/20261220_1502_tg1024_summary_xellm-mtp_33f4b57.csv) |
| unsloth/Qwen3.5-9B-MTP-GGUF:Q4_0            |         1,024 |    [511.28](docs/bench/20261220_2112_pp_xellm_ngen.csv) | [18.29](docs/bench/20261220_1502_tg1024_summary_xellm_33f4b57.csv) | [23.54 MTP](docs/bench/20261220_1502_tg1024_summary_xellm-mtp_33f4b57.csv) |

MTP sped up Qwen3.5, Gemma-4, Bonsai-2.5, and Qwen4, while Inkling-2 Mini was faster with standard decoding than DSpark.

### Speed tables vs llama.cpp

<details>
<summary>Speed tables</summary>

The numerical version of the plots below. `xellm` PP is from [this CSV](docs/bench/20261220_2112_pp_xellm_ngen.csv), llama.cpp PP from [Vulkan](docs/bench/20261205_0226_pp_llama-vulkan_15dd330d.csv) and [SYCL](docs/bench/20261205_0226_pp_llama-sycl_15dd330d.csv), and the TG numbers from the summary CSVs linked in [docs/bench](docs/bench/README.md).

**Prompt processing at 1,024 tokens** (tok/s, median of three reps[^bonsai]):

| Model          | Weights        |    xellm | llama.cpp Vulkan | llama.cpp SYCL |
| -------------- | -------------- | -------: | ---------------: | -------------: |
| Qwen4-35B-A3B  | UD-IQ4_XS      |   409.22 |            46.49 |         360.31 |
| Bonsai-2.5-27B | PTQ1_0         |   242.11 |            25.52 |         113.69 |
| Inkling-2 Mini | IQ4_NL         |   148.87 |            71.78 |          88.72 |
| LFM3-1.7B      | QAD-Q4_0       | 2,461.77 |         1,232.63 |       1,966.17 |
| Gemma-4-12B    | QAT UD-Q4_K_XL |   336.08 |           173.22 |         319.96 |
| Qwen3.5-9B     | Q4_0           |   511.28 |           320.21 |         484.65 |

**Standard token generation** (tok/s over the full generation target):

| Model          | xellm | llama.cpp Vulkan | llama.cpp SYCL |
| -------------- | ----: | ---------------: | -------------: |
| Qwen4-35B-A3B  | 23.59 |            10.90 |          12.53 |
| Bonsai-2.5-27B | 12.43 |                — |              — |
| Inkling-2 Mini | 19.84 |             9.30 |           6.18 |
| LFM3-1.7B      | 80.40 |            33.16 |          40.12 |
| Gemma-4-12B    | 13.43 |             7.13 |           6.36 |
| Qwen3.5-9B     | 18.29 |            10.37 |          11.22 |

**Speculative token generation** (tok/s; method in the last column):

| Model          |         xellm | llama.cpp Vulkan | llama.cpp SYCL | Method |
| -------------- | ------------: | ---------------: | -------------: | ------ |
| Qwen4-35B-A3B  |         24.48 |                — |              — | MTP    |
| Bonsai-2.5-27B | 22.89[^nextn] |                — |              — | NextN  |
| Inkling-2 Mini |         10.03 |             8.39 |           6.02 | DSpark |
| LFM3-1.7B      |             — |                — |              — | —      |
| Gemma-4-12B    |         18.60 |            17.25 |          15.87 | MTP    |
| Qwen3.5-9B     |         23.54 |            17.92 |          19.15 | MTP    |

[^bonsai]: Bonsai-2.5-27B llama.cpp numbers were recorded on the Prism llama.cpp fork (commit `0d29824ee`) rather than `15dd330d`, since it needs that fork.

[^nextn]: Bonsai-2.5-27B uses the model's embedded NextN heads; xellm exposes this as its MTP path.

</details>

### Benchmark plots

<details open>
<summary><strong>Qwen4-35B-A3B</strong> · Standard decoding and MTP</summary>

![Qwen4 with and without MTP over 256 tokens](docs/bench/20261220_1502_tg256_compare_xellm-mtp-33f4b57_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

![Qwen4 prompt processing throughput across prompt sizes (log scale)](docs/bench/20261220_1502_pp_compare_Qwen4-35B-A3B-UD-IQ4_XS_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

</details>

<details>
<summary><strong>Bonsai-2.5-27B</strong> · Standard and embedded NextN</summary>

![Bonsai generation with and without NextN over 1,024 tokens](docs/bench/20261220_1502_tg1024_compare_Bonsai-2.5-27B_xellm-mtp-33f4b57_xellm-33f4b57.png)

![Bonsai prompt processing throughput across prompt sizes (log scale)](docs/bench/20261225_1306_pp_compare_Bonsai-2.5-27B_xellm-bfe38ca_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

</details>

<details>
<summary><strong>Inkling-2 Mini</strong> · Standard decoding (<code>IQ4_NL</code>)</summary>

![Inkling-2 Mini generation over 256 tokens](docs/bench/20261225_1306_tg256_compare_Inkling-2-Mini-IQ4_NL_xellm-bfe38ca_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

![Inkling-2 Mini prompt processing throughput across prompt sizes (log scale)](docs/bench/20261225_1306_pp_compare_Inkling-2-Mini-IQ4_NL_xellm-bfe38ca_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

</details>

<details open>
<summary><strong>LFM3-1.7B</strong> · Standard decoding against llama.cpp Vulkan and SYCL</summary>

![LFM3 generation rates over 1,024 tokens for xellm, Vulkan and SYCL](docs/bench/20261220_1502_tg1024_compare_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

![LFM3 prompt processing throughput across prompt sizes (log scale)](docs/bench/20261220_1502_pp_compare_LFM3-1.7B_Q4_0_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

[Prompt processing across KV depths](docs/bench/20261220_1502_pp_compare_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d_depths.png)

</details>

<details>
<summary><strong>Gemma-4-12B</strong> · Standard and MTP across three backends</summary>

![Gemma-4 generation with and without MTP over 1,024 tokens](docs/bench/20261220_1502_tg1024_compare_gemma-4-12B_QAT_UD-Q4_K_XL_xellm-mtp-33f4b57_xellm-33f4b57_llama-vulkan-mtp-15dd330d_llama-vulkan-15dd330d_llama-sycl-mtp-15dd330d_llama-sycl-15dd330d.png)

![Gemma-4 prompt processing throughput across prompt sizes (log scale)](docs/bench/20261220_1502_pp_compare_gemma-4-12B_QAT_UD-Q4_K_XL_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

</details>

<details>
<summary><strong>Qwen3.5-9B</strong> · Standard and MTP across three backends</summary>

![Qwen3.5 generation with and without MTP over 1,024 tokens](docs/bench/20261220_1502_tg1024_compare_xellm-mtp-33f4b57_xellm-33f4b57_llama-vulkan-mtp-15dd330d_llama-vulkan-15dd330d_llama-sycl-mtp-15dd330d_llama-sycl-15dd330d.png)

![Qwen3.5 prompt processing throughput across prompt sizes (log scale)](docs/bench/20261220_1502_pp_compare_Qwen3.5-9B-Q4_0_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

</details>

[All plots and CSVs](docs/bench/README.md)

### Verification and benchmarking methodology

Correctness starts with unit tests, synthetic scalar FP32 reference layers ([`tests/test_reference.c`](tests/test_reference.c)), and GPU-vs-CPU parity checks covering quantization kernels and vision encoders.

All six benchmarked models are checked over the exact same **128 teacher-forced token IDs (temperature 0)** across four paths: `xellm` GPU PP (`n=128`), `xellm` CPU TG (`n=1`, `Q8` activations), `llama.cpp` SYCL PP (`n=128`), and `llama.cpp` CPU TG (`n=1`, `Q8` activations), using [`tools/verify_logit_matrix.py`](tools/verify_logit_matrix.py). Reporting both internal PP-vs-TG comparisons and cross-engine comparisons calibrates `Q8` activation quantization and MoE router-boundary noise. With optional unquantized float activations on CPU (`--fp16`), `xellm` CPU TG matches `llama.cpp` SYCL PP within `0–1/128` mismatches on all non-Qwen4 models ([`--fp16` CSV](docs/bench/logit_parity_128_fp16.csv)). Each cell below shows **`mean_cos` (`X/128` argmax mismatches)** ([full CSV](docs/bench/logit_parity_128.csv)):

| Model                         | `xellm` GPU PP vs CPU TG | `llama.cpp` SYCL PP vs CPU TG | `xellm` CPU TG vs SYCL PP | `xellm` GPU PP vs SYCL PP |
| ----------------------------- | ------------------------ | ----------------------------- | ------------------------- | ------------------------- |
| Qwen4-35B-A3B (`UD-IQ4_XS`)   | `0.9970` (10/128)        | `0.9946` (11/128)             | `0.9969` (9/128)          | `0.9992` (5/128)          |
| Bonsai-2.5-27B (`PTQ1_0`)     | `1.0000` (2/128)         | `1.0000` (1/128)              | `1.0000` (3/128)          | `1.0000` (1/128)          |
| Inkling-2-Mini (`UD-Q4_K_XL`) | `0.9996` (2/128)         | `0.9995` (2/128)              | `0.9995` (2/128)          | `0.9997` (0/128)          |
| LFM3-1.7B (`QAD-Q4_0`)        | `0.9996` (5/128)         | `0.9996` (6/128)              | `0.9996` (4/128)          | `1.0000` (1/128)          |
| Gemma-4-12B (`UD-Q4_K_XL`)    | `0.9991` (7/128)         | `0.9992` (6/128)              | `0.9991` (6/128)          | `1.0000` (1/128)          |
| Qwen3.5-9B (`Q4_0`)           | `0.9998` (3/128)         | `0.9997` (3/128)              | `0.9998` (4/128)          | `1.0000` (1/128)          |

<details>
<summary>Full breakdown (mean cos, min cos, argmax mismatches)</summary>

| Comparison                    | Model                         | Mean cos  | Min cos   | Argmax (T=0) |
| ----------------------------- | ----------------------------- | --------- | --------- | ------------ |
| `xellm` GPU PP vs CPU TG      | Qwen4-35B-A3B (`UD-IQ4_XS`)   | `0.99697` | `0.97712` | 10/128       |
|                               | Bonsai-2.5-27B (`PTQ1_0`)     | `0.99999` | `0.99993` | 2/128        |
|                               | Inkling-2-Mini (`UD-Q4_K_XL`) | `0.99955` | `0.99431` | 2/128        |
|                               | LFM3-1.7B (`QAD-Q4_0`)        | `0.99961` | `0.99864` | 5/128        |
|                               | Gemma-4-12B (`UD-Q4_K_XL`)    | `0.99911` | `0.99619` | 7/128        |
|                               | Qwen3.5-9B (`Q4_0`)           | `0.99983` | `0.99878` | 3/128        |
| `llama.cpp` SYCL PP vs CPU TG | Qwen4-35B-A3B (`UD-IQ4_XS`)   | `0.99464` | `0.97270` | 11/128       |
|                               | Bonsai-2.5-27B (`PTQ1_0`)     | `0.99999` | `0.99998` | 1/128        |
|                               | Inkling-2-Mini (`UD-Q4_K_XL`) | `0.99954` | `0.99390` | 2/128        |
|                               | LFM3-1.7B (`QAD-Q4_0`)        | `0.99961` | `0.99876` | 6/128        |
|                               | Gemma-4-12B (`UD-Q4_K_XL`)    | `0.99924` | `0.99779` | 6/128        |
|                               | Qwen3.5-9B (`Q4_0`)           | `0.99968` | `0.99853` | 3/128        |
| `xellm` CPU TG vs SYCL PP     | Qwen4-35B-A3B (`UD-IQ4_XS`)   | `0.99693` | `0.97886` | 9/128        |
|                               | Bonsai-2.5-27B (`PTQ1_0`)     | `0.99999` | `0.99993` | 3/128        |
|                               | Inkling-2-Mini (`UD-Q4_K_XL`) | `0.99951` | `0.99435` | 2/128        |
|                               | LFM3-1.7B (`QAD-Q4_0`)        | `0.99962` | `0.99866` | 4/128        |
|                               | Gemma-4-12B (`UD-Q4_K_XL`)    | `0.99914` | `0.99633` | 6/128        |
|                               | Qwen3.5-9B (`Q4_0`)           | `0.99985` | `0.99875` | 4/128        |
| `xellm` GPU PP vs SYCL PP     | Qwen4-35B-A3B (`UD-IQ4_XS`)   | `0.99921` | `0.98225` | 5/128        |
|                               | Bonsai-2.5-27B (`PTQ1_0`)     | `0.99999` | `0.99997` | 1/128        |
|                               | Inkling-2-Mini (`UD-Q4_K_XL`) | `0.99967` | `0.99469` | 0/128        |
|                               | LFM3-1.7B (`QAD-Q4_0`)        | `0.99999` | `0.99998` | 1/128        |
|                               | Gemma-4-12B (`UD-Q4_K_XL`)    | `0.99998` | `0.99995` | 1/128        |
|                               | Qwen3.5-9B (`Q4_0`)           | `0.99998` | `0.99997` | 1/128        |

</details>

Benchmarks run sequentially with warm page caches and automatic cold-cache detection via [`tools/bench_compare.py`](tools/bench_compare.py), which saves per-commit CSV results. Prompt processing (`pp`) reports the median of three repetitions, while token generation (`tg`) measures continuous SSE-streamed throughput. In the prompt-processing plots, `xellm` splits after its peak when a larger batch regresses: the solid line holds at the capped peak batch throughput, while the dashed line shows the raw un-capped measurement (comparison backends are plotted as solid lines throughout).

## Local server

Start the server with `xellm serve <model> --port 8080`. It exposes `/v1/models`, `/v1/completions`, and `/v1/chat/completions` with streaming, reasoning output, vision inputs, and prefix caching. From another terminal, try the following request.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM3-VL-2B-QAD-Q4_0",
    "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
    "stream": true
  }'
```

## Memory and caching

### Persistent prompt cache

Chat and the server save processed prompt prefixes on disk by default. When a new request starts with a saved prefix, xellm can skip that work. For single completions, enable caching with `xellm run <model> --kv-cache -p "The capital of Italy is"`.

```sh
xellm chat <model> --kv-cache-max 2G
xellm cache list
```

Each cache directory starts with a **1 GiB** budget shared across models. The last positive `--kv-cache-max` value is saved in `index.bin`. In this example, later sessions keep the 2 GiB limit even when you omit the flag. You can also set it with `xellm cache list --kv-cache-max 2G`. A smaller limit takes effect on the next cache write.

Use `--kv-cache-dir` for a separate cache. `xellm cache clear` removes cached prefixes and keeps the budget. To skip the disk cache for one session, use `--no-kv-cache` or `--kv-cache-max 0`.

### TurboQuant

During generation, attention keeps keys and values (KV) for earlier tokens. The optional `--kv-tq4` mode compresses those vectors to 4 bits per value plus a scale. For a 128-element vector, that takes **66 bytes instead of 256 bytes** in the usual 16-bit format. The saving applies to attention data only. Model weights and other session state still take space.

```sh
xellm chat <model> --kv-tq4
```

TurboQuant is lossy and can change the answer. Try it when memory limits your context length. Processing a long prompt can take more time with compression enabled.

<details>
<summary><strong>Qwen4-35B-A3B long-context decode & KV memory savings (0 → 128K)</strong></summary>

For a 256-dim head (`Qwen4-35B-A3B`, 10 QSA attention layers × 2 KV heads), `--kv-tq4` stores **130 bytes** instead of **512 bytes** (**3.94× smaller**, **74.6% KV RAM saved**) while staying slightly faster than FP16 KV across 0–128K context ([CSV](docs/bench/20261225_1358_qwen4_kv_tq4_depth.csv)):

| Context |   FP16 KV | TQ4 KV (`--kv-tq4`) |  Memory saved |   Decode (FP16 → TQ4) |
| ------: | --------: | ------------------: | ------------: | --------------------: |
|     32K |   640 MiB |           162.5 MiB | **477.5 MiB** | 23.6 → **24.1 tok/s** |
|     64K |  1.25 GiB |             325 MiB |   **955 MiB** | 23.2 → **23.7 tok/s** |
|    128K |  2.50 GiB |             650 MiB |  **1.87 GiB** | 21.7 → **22.9 tok/s** |
|      1M | 20.00 GiB |            5.08 GiB | **14.92 GiB** |                     — |

![Qwen4-35B-A3B long-context decode FP16 KV vs TQ4 KV](docs/bench/20261225_1358_qwen4_kv_tq4_depth.png)

</details>

## Speculative decoding

**Every supported model can use n-gram lookup in `chat` and text `run` requests.** It needs no extra weights. When the last few tokens repeat an earlier passage in the prompt or answer, xellm proposes the tokens that followed that passage. The main model verifies the draft in one pass.

```sh
xellm chat <model> --ngram                 # Use token history alone
xellm chat <model> --spec --display-spec   # Highlight accepted drafts
```

Drafting is opt-in. `--spec` combines lookup with an available model-specific drafter. **Lookup gets the first try.** If it finds no match, xellm tries the enabled drafters in order, DSpark then MTP. The first method to propose tokens supplies the draft. If none does, generation advances one token normally.

Use `--ngram --mtp` or `--ngram --dspark` to choose a combination. In chat, `/ngram`, `/mtp` and `/dspark` toggle individual methods. The server supports DSpark or MTP. The dedicated OCR command uses its own generation path.

### How the lookup windows adapt

With n-gram lookup alone, xellm matches the last **4 tokens** and proposes up to **4 more**. With an MTP or DSpark draft limit of 4, it looks for an **8-token match** and proposes up to **6 tokens**.

The model supplies the draft limit unless you set `--mtp-draft` or `--dspark-draft`. Let `K` be the largest active limit, capped at 15. The match length defaults to `max(4, 2 × K)` and the proposal limit to `max(4, floor(1.5 × K))`, capped at 15 tokens. Use `--ngram-n` and `--ngram-draft` to override them independently.

## Model and hardware reference

### Supported models

The last column lists drafters available in addition to n-gram lookup. Gemma-4 uses MTP through a separate assistant GGUF. Place the matching `mtp-*.gguf` beside the model for automatic discovery with `--mtp`, or specify it with `--mtp-path`. NextN models carry their MTP weights in the main GGUF.

| Family                         | Image input                                   | Additional drafter                   |
| ------------------------------ | --------------------------------------------- | ------------------------------------ |
| Qwen4-35B-A3B                  | With matching `mmproj` (`--with-vision`)      | MTP (embedded NextN)                 |
| Ternary Bonsai 2.5 27B         | —                                             | MTP (embedded NextN)                 |
| Inkling-2 Mini                 | With matching `mmproj` (`--with-vision`)      | DSpark drafter                       |
| LiquidAI LFM2 / LFM3           | LFM3-VL and LFM3-Omni with matching projector | —                                    |
| LightOnOCR-3-4B                | Page images (`xellm ocr`)                     | —                                    |
| Gemma-4 dense                  | With matching `mmproj` (`--with-vision`)      | MTP (separate assistant GGUF)        |
| Qwen3.5 dense, up to 64 layers | With matching `mmproj` (`--with-vision`)      | MTP (embedded NextN, when available) |

<details>
<summary>Supported GGUF tensor types</summary>

`Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `PTQ1_0`, and `BF16` for linear and MoE weights; `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, and `PTQ1_0` for embeddings and output heads; `IQ4_NL`, `Q8_0`, `Q5_1`, `Q4_0`, and `Q4_1` for Qwen4 per-layer embeddings (`per_layer_token_embd`). Full `BF16`/`F16` GGUFs and `<4-bit` quants (`Q2_K`, `Q3_K`, `IQ1`, `IQ2`, `IQ3`) are not supported.

</details>

### CPU and Intel GPU builds

The standalone C engine loads GGUF files directly. Python is only needed during the build. The runtime requires neither SYCL nor llama.cpp. The CPU generates tokens while a compatible GPU can handle prompt processing and vision encoding.

The build detects OpenSSL automatically. Set `HF=0` to build for local files only or `HF=1` to require download support. Check `xellm doctor` to see which features were built.

For Intel GPU support, install the Level Zero headers, loader and compute runtime, plus Intel's `ocloc` compiler. Run `make -j` with GNU Make 4.3 or newer. The build detects the SDK automatically. A GPU build needs the Level Zero loader at startup and can fall back to CPU execution when no compatible device is present. Use `xellm --version` to check the revision and build mode.

Inspect a model with `xellm info <model>`. Run `xellm <command> --help` for command-specific options.

## Documentation

- [Architecture](ARCHITECTURE.md) covers the execution model, module boundaries, and streaming pipeline.
- [Developer guides and measurements](docs/README.md) include an inference walkthrough and a guide to adding a model.
- [Research log](RESEARCH.md) records hardware constraints, experiments, and decisions.
- [Roadmap](TODO.md) tracks open work.

## Contributing

This is mostly a personal project and testbed for ideas I want to try, so I welcome feedback and small, focused PRs. Please open an Issue or start a Discussion first so we can talk through the change before sending a PR — I prefer handling larger features and architectural changes myself.

Feel free to fork and experiment with it as well, just don't expect long-term stability.

## License

Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE). Model weights remain subject to their respective licenses.
