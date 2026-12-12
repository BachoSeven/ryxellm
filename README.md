# lfmolith

> [!NOTE]
> This project was entirely vibe-coded over several months. While it now includes extensive oracle-based verification tests to check numerical accuracy, bugs may still exist.
>
> It started as a from-scratch port of Xenolith (which targets Gemma 4 26B A4B) to LiquidAI's LFM3 — a small model that is fast and surprisingly capable for simple agentic and vision tasks. I run it on a laptop with an Intel Core Ultra 7 255H and an Intel Arc 140T iGPU: SYCL works well enough, but I wanted to see how far a custom Level Zero XMX + AVX-VNNI engine could be pushed, and how well modern LLMs (even Sonnet 5.5 and Gemini Flash 3.x) can write an iGPU inference engine from scratch.
>
> Early on, the codebase diverged substantially from Xenolith, leaving little in common beyond the overall structure and a few kernels. Once LFM3 support matured, I expanded it to several other small/medium models (originally `lfmolith`, transitioning toward `xellm`). Results below show what Intel iGPUs can achieve.

A self-contained C inference engine with **Intel Level Zero XMX GPU + AVX-VNNI hybrid acceleration** for **LiquidAI LFM3 / LFM3-VL**, **Qwen3.5** (GDN, including **LightOnOCR-3-4B** for CLI OCR), **Gemma-4**, **Ternary Bonsai 2.5 27B** (`PTQ1_0`), and **Inkling-2** (`inkling2`, `inkling2_loop`) GGUF models (`LFM3-1.7B-QAD-Q4_0.gguf`, `Qwen3.5-9B-Q4_0.gguf`, `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`, `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, `Inkling-2-Mini-IQ4_NL.gguf`). Inspired by [Xenolith](https://github.com/simoneiacomino/xenolith) (minimal standalone C, hand-written kernels, exact ShortConv/GDN + KV checkpoint rewind, and an in-tree reference oracle).

* **Zero external framework dependencies**: Only `libc`, `libm`, `pthreads`, `libdl`, `libreadline`, and `libpng` (CLI figure export) (plus header-only `src/vendor/` libs `stb_ds.h`, `stb_image.h`, `json.h`, and Intel Level Zero `libze_loader.so.1` loaded dynamically via `dlopen` when available). No `llama.cpp` or SYCL runtime required.
* **Direct GGUF v3 & BPE Tokenizer**: Bounds-checked `mmap` reader, full tensor shape/type verification, multimodal `mmproj` vision encoders (`lfm3vl` and `qwen3vl_merger`), and GPT-2 byte-level BPE tokenizer (`lfm2` / `qwen2` / `gemma4` / `gpt4o` pre-tokenizers + special tokens).
* **Inkling-2 MoE & Looped Architecture (`inkling2`, `inkling2_loop`)**: Supports `IQ4_NL` quantization, looped core layers (`loop.core` multi-pass execution with gate-projected recurrence), block attention residuals (`attn_res_block`), relative-position sink attention, and top-8 MoE routing with `SiTU` activation and hybrid USM staging.
* **Hybrid AVX-VNNI CPU + Intel Arc XMX GPU Pipeline**:
  * **Prefill (`pp`)**: Defaults to **GPU XMX FP16 activations with on-the-fly quantized weight dequantization** (`--act-f16`, matching `llama.cpp` numerical precision while avoiding `Q8_0` outlier drift and `fp16_b_buf` memory bloat, and running faster at small batches like `pp16` and within `0–6%` up to `pp512`), alongside GPU ShortConv & GDN recurrence/norm-gate and `D=128/256/512` XMX FlashAttention. Users can optionally enable the quantized **INT8 DPAS `Q8_0` activation path** (`--act-q8` / `--no-act-f16` / `LFMX_ACT_Q8=1`, with 128-thread SLM64 tiling, `intel_sub_group_block_read8`, fused `gate+up+act -> block_q8`, and adaptive `8 MiB` L2 workgroup swizzling) for peak `pp1024` throughput (**2,325 tok/s** on `LFM3-1.7B`), or `--act-f32` for split-FP16 F32 activations.
  * **Decode (`tg`)**: Low-latency AVX-VNNI / AVX2 `Q4_0`, `Q4_1`, `IQ4_NL`, `Q5_K`, `Q6_K`, and `Q8_0` $\times$ `Q8_K` matvec + zero-stack small-batch (`n=2..6`) verify kernels with zero-copy USM host-cached FP16 KV cache and speculative MTP support. Reaches **~73–85 tok/s** on `LFM3-1.7B` (`1.59x–2.04x` over `llama.cpp` Vulkan/SYCL across 4K context), and **21.7 tok/s** on `Qwen3.5-9B` with `--mtp` (**+25%** over `llama.cpp` MTP).
* **Agentic Chat REPL & OpenAI HTTP Server**:
  * Interactive multi-turn ChatML REPL (`lfmolith chat`) with streaming Markdown, collapsible `<think>` blocks, agentic tools (`--tools read`: `read`, `glob_files`, `grep_files`; `--tools read,write`: in-memory VFS overlay with `write_file`/`edit`, live word-level colored diffs, `/diff`, `/approve`/`/ok`, `/discard`), `/theme [light|dark|auto]`, `Ctrl+O` display modes (`compact`, `standard`, `full`), and instant `/undo` via exact ShortConv + KV checkpoints.
  * OpenAI-compatible HTTP server (`lfmolith serve`) supporting `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, SSE streaming (`stream: true`), `reasoning_content`, `--mtp` speculative decoding, and automatic prefix checkpoint caching.

## Benchmarks (`lfmolith` vs `llama.cpp`)

Measured on **Intel Core Ultra 7 255H** (Arrow Lake-H, AVX-VNNI) + **Intel Arc 140T** (`0x7d51`, XMX, shared LPDDR5x) using [`tools/bench_compare.py`](tools/bench_compare.py) (`lfmolith` `2b2a473` for `pp`, `8c7919a` for `tg`, vs `llama.cpp` `f2f85fb3` Vulkan & SYCL, 14 CPU threads):

| Model | Backend | `tg` 4K Avg (tok/s) | 4K Wall (s) | `pp16` @ d=0 | `pp512` @ d=0 | `pp1024` @ d=0 |
|---|---|---:|---:|---:|---:|---:|
| **LFM3-1.7B Q4_0** | **`lfmolith`** | **73.4** | **55.8** | **719** | **2,101** | **2,325** |
| | `llama.cpp` (Vulkan) | 36.4 | 112.8 | 270 | 779 | 954 |
| | `llama.cpp` (SYCL) | 36.0 | 115.0 | 103 | 1,849 | 1,922 |
| **Qwen3.5-9B-Q4_0** | **`lfmolith`** | **17.3** | **236.2** | **164** | **493** | **512** |
| | `llama.cpp` (Vulkan) | 10.5 | 390.3 | 65 | 313 | 278 |
| | `llama.cpp` (SYCL) | 10.2 | 402.4 | 24 | 430 | 436 |
| **gemma-4-12B QAT UD-Q4_K_XL** | **`lfmolith`** | **11.5** | **357.0** | **116** | **344** | **347** |
| | `llama.cpp` (Vulkan) | 7.2 | 567.8 | 50 | 198 | 171 |
| | `llama.cpp` (SYCL) | 5.7 | 727.5 | 15 | 254 | 266 |

Across 4,096 generated tokens (`ctx = 5120`), `lfmolith` delivers **1.59x–2.04x** higher decode throughput than both `llama.cpp` Vulkan and SYCL across all three models, and beats both Vulkan and SYCL across the full prefill range (`pp2–pp1024`, including small MTP chunks where `lfmolith` is **2.3–2.7x** faster than Vulkan and **4.8–7.8x** faster than SYCL at `pp16`). Full CSVs are in [`docs/bench/`](docs/bench/).

![Token Generation Speed vs Context (~4K tokens)](docs/bench/20261114_1808_tg_compare_lfmolith-8c7919a_llama-vulkan-f2f85fb3_llama-sycl-f2f85fb3.png)

![Prefill Throughput Comparison — lfmolith vs llama.cpp](docs/bench/20261119_1923_pp_compare_lfmolith-2b2a473_llama-vulkan-f2f85fb3_llama-sycl-f2f85fb3.png)

### Inkling-2 Mini (`inkling2_loop`, `IQ4_NL`, 26B-A MoE)

Measured on **Intel Core Ultra 7 255H** + **Intel Arc 140T** (`Inkling-2-Mini-IQ4_NL.gguf`, `lfmolith bench` median of 3 vs `llama-bench` SYCL `c212d25a` `-r 3`):

| Backend | `pp16` (tok/s) | `pp128` (tok/s) | `pp512` (tok/s) | `tg64` (tok/s) |
|---|---:|---:|---:|---:|
| **`lfmolith` GPU (`--gpu --act-f16`)** | 32.71 | 48.22 | 78.33 | 12.94 |
| **`lfmolith` CPU (`--no-gpu`)** | **35.13** | 41.34 | 39.66 | **14.58** |
| `llama.cpp` (SYCL) | 22.34 | **78.39** | **106.55** | 6.72 |

`lfmolith` delivers **~1.9x–2.2x** higher decode (`tg64`) throughput than `llama.cpp` SYCL and **1.46x–1.57x** faster small-batch `pp16` (auto-dispatched to CPU via default `gpu_min_n = 96` for `inkling2` / `inkling2_loop` MoE).

### Ternary Bonsai 2.5 27B (`qwen35`, `PTQ1_0`)

Latest exact-projection MTP TG512 comparison: baseline **24.65 tok/s**, optimized **24.38 tok/s** (-1.1%; no measured end-to-end gain). Complete reasoning/answer text matched for the captured pair. See [results and configuration](docs/bench/bonsai_mtp_exact/e2e/RESULTS.md).

![Bonsai TG512 exact-projection comparison](docs/bench/bonsai_mtp_exact/e2e/tg512_compare.png)

Supports `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (5,933.5 MiB packed / 6,490.0 MiB repacked) with 8-row repacked 2-bit ternary weights (`repack_ptq1_0`), explicit signed block Walsh-Hadamard transforms, inverse embedding lookup, grouped GDN output projection (`gdn_v_grouped`), **CPU AVX-VNNI `Q8` decode** (`dot8_ptq1_0`/`dot16_ptq1_0`), **Intel Arc GPU XMX prefill** (`gemm_ptq1_0_f16_xmx_slm64` / `gemm_ptq1_0_f32_xmx_slm64` + `hadamard_f16` / `hadamard_f32`), and **NextN MTP** (`--mtp`, 1-layer predictor). Vision encoding for Bonsai is not supported.

Measured on **Intel Core Ultra 7 255H** + **Intel Arc 140T** (`-t 10 --reps 3 --depth 0`, median of 3; `tg1024` with `--mtp --mtp-draft 3 --mtp-p-min 0.5`):

| Backend | `pp16` (tok/s) | `pp128` (tok/s) | `pp512` (tok/s) | `pp1024` (tok/s) | `tg32` (tok/s) | `tg1024` MTP (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **`lfmolith` Auto (`--act-q8` XMX INT8 pp + CPU Q8 tg, `ee4ea33`)** | **53.14** | **126.29** | **138.46** | **136.30** | **13.02** | **24.73** |
| **`lfmolith` GPU (`--gpu --act-f16`)** | 41.14 | 108.36 | 124.98 | — | 12.42 | — |
| **`lfmolith` CPU (`--no-gpu`)** | 43.93 | 43.34 | 41.35 | — | 12.54 | — |

![Bonsai 2.5 27B Prefill Throughput (pp2..pp1024)](docs/bench/20261128_2145_pp_compare_Bonsai-2.5-27B_lfmolith-ee4ea33.png)

![Bonsai 2.5 27B TG1024 MTP](docs/bench/20261128_2145_tg1024_compare_Bonsai-2.5-27B_lfmolith-mtp-ee4ea33.png)

With `--mtp` (`--no-gpu -t 10 --mtp --mtp-draft 3 --mtp-p-min 0.5 --temp 0`), Bonsai reaches **24.9 tok/s** on the TG512 reasoning bracket (`83.9%` acceptance, **+4.2%** from pairing `qs0`/`qs1` in `gemm16_ptq1_0_{2,3,4}` to eliminate activation spills — [unpack/sched report](docs/bench/bonsai_mtp_exact/gemm16_unpack_sched/RESULTS.md)) and **22.24 eff tok/s** overall across reasoning (`25.79`), code (`22.14`), and prose (`19.63`, `K=3` best of `K=1..4` — [draft sweep](docs/bench/bonsai_mtp_exact/draft_length_sweep/RESULTS.md)), vs **12.54–12.95 tok/s** without MTP. In `./bench/bench_ptq` (median of 3), repacked `dot16_ptq1_0` delivers **26.31×–30.29×** speedup over row dequantization + `dot_f32` across widths 5120–17408. See also [Bonsai MTP projection experiments](docs/bench/bonsai_mtp_exact/RESULTS.md) and [Bonsai verification & benchmark results](docs/bench/bonsai_cpu/RESULTS.md).

## Build, test, run

Install the libpng development headers for CLI builds (`libpng-dev` on Debian/Ubuntu).

```sh
# Download the GGUF model (~1 GB)
hf download LiquidAI/LFM3-VL-2B-GGUF LFM3-VL-2B-QAD-Q4_0.gguf \
  --local-dir ./models/liquidai-lfm3-vl-2b-gguf

make                       # ./bin/lfmolith, ./tools/mkgguf (compiles src/gpu.cl if ocloc + Level Zero headers exist)
make check                 # 13 C unit/reference/spec/vision test suites + Python tests (needs no real model)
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

#### LightOnOCR-3-4B

Put the decoder and matching projector in the same directory. The Q8_0 pair published by
[prithivMLmods](https://huggingface.co/prithivMLmods/LightOnOCR-3-4B-GGUF)
uses `LightOnOCR-3-4B.Q8_0.gguf` and `LightOnOCR-3-4B.mmproj-q8_0.gguf`.

```sh
./bin/lfmolith ocr models/prithivmlmods-lightonocr-3-4b-gguf/LightOnOCR-3-4B.Q8_0.gguf \
  --image page.png > page.md
```

`ocr` and `run --image` accept one page image and auto-detect the adjacent projector.
Use `--mmproj FILE` to select a projector explicitly, `--image-max-size N` to change
the 2,048-pixel long-edge cap. LightOnOCR uses Pillow-style antialiased bicubic
RGB resizing with horizontal and then vertical passes. The default `grounding`
prompt returns labeled layout blocks with bounding boxes on a 0–1000 scale,
figure descriptions, and chart data where recognized. Figure crops are embedded
as PNG data URLs in stdout. Use `-O` or `--output-md` to also save a standalone
`page.md` beside `page.png`. Existing Markdown files are preserved.
Use `-d` or `--dir` to create `page/page.md` and numbered PNGs for `page.png` in
the current directory. In directory mode, the Markdown links to the PNGs by
relative path. Pass `-p ''` for plain transcription.

OCR uses the chat loading bar on terminal stderr. On terminal stdout it streams
rendered Markdown during decoding and dims grounding markers. Figure previews
are twice as large where the terminal has room, with italic descriptions. Inline
previews work in Ghostty, Kitty, iTerm2, and Sixel terminals such as foot. Chat uses the same
graphics protocols to preview staged images. Set `LFMX_IMAGE_PROTOCOL=kitty`,
`iterm`, `sixel`, or `none` to override detection, or use `auto` for the default.
Unrecognized terminals and terminal multiplexers use text by default.
Redirect stdout to save Markdown with embedded PNGs, or use `--raw` to write the
same Markdown directly to a terminal.

Inspect or refine OCR boxes without rerunning the model:

```sh
uv run --script tools/refine_ocr_layout.py page.png page/page.md --output-dir page-refined.local
```

The script accepts normalized grounding markers, relative figure PNGs, or inline
PNG data URLs. It estimates the page background with a median filter, detects
raw ink components and one level of grouping in OpenCV, and fits a robust
page-wide scale and translation before matching individual boxes by overlap
and squared edge displacement.
Ghostty and Kitty show the final side-by-side comparison inline. Use `--steps`
to include intermediate images or `--overlay-only` to view the original predictions.
`--method edges` uses page-wide translation, penalizes new overlap, and can
extend text boxes along matching ink on the same line. `--method layout` also
compares facing gaps and side alignment between directional neighbors and looks for formula rows beside
corrected figures. The default method is `baseline`.
`--output-dir` saves the selected PNGs, aligned Markdown, and updated crops.

Vision encoding and multimodal rotary position preparation run on the CPU. Supported
decoder matrix operations can run on Intel Arc.

The built-in file tools use paths relative to the directory where you start
`lfmolith`, for example `foo/bar.txt`. Tab completes the write commands when
write tools are enabled. Absolute paths, paths that escape that directory, and symlinks
are rejected. `read` takes `path`, optional 1-based `offset`, and
optional `limit`. Lines use unpadded prefixes such as `42: `. Pages contain
up to 2,000 lines or 50 KiB and show the next offset when more lines are
available. `edit` takes `path`,
`oldString`, `newString`, and optional `replaceAll`. Edits are visible
to subsequent reads and stay staged until `/approve`. To create a file,
pass an empty `oldString` and put the full contents in `newString`.
Approval creates missing parent directories. The terminal reports pending
writes and offers `/diff` and `/discard`.

`--act-f16` (GPU XMX FP16 activations with on-the-fly weight dequantization, enabled
by default) matches `llama.cpp` numerical precision out of the box with zero extra
weight memory; pass `--act-q8` (or `--no-act-f16` / `LFMX_ACT_Q8=1` / `LFMX_ACT_F16=0`)
to opt into the quantized INT8 DPAS `Q8_0` prefill path for peak `pp1024` throughput,
or `--act-f32` (`LFMX_ACT_F32=1`) for split-FP16 F32 activations.

`--gpu-min-n N` selects the minimum token batch for automatic GPU dispatch
(CLI override, then `LFMX_GPU_MIN_N`, then the architecture default).
`--gpu-head` enables the experimental GPU output head (default: `--no-gpu-head`).
With GPU acceleration enabled, Qwen4 models with a repacked Q6_K head can use a
standalone single-token kernel below the trunk's GPU batch threshold. It uses
the existing CPU Q8 activation quantization and requires a head without output
normalization or logit softcap. Batched speculative verification can use fused
RMSNorm/Q8 preparation, quantized GEMM, and logit softcap while preserving the
hidden states needed by MTP. Unsupported cases and single-token assistant
drafting use the existing head dispatch.

On the Qwen4 decode experiment branch, `LFMX_QWEN4_HEAD_VARIANT=compact` or
`two-rows` selects an alternate single-token GPU head. `LFMX_QWEN4_HEAD_TIMING=1`
logs host quantization and logits copy times and samples paired GPU kernel
timings every 64 calls. `LFMX_QWEN4_SHARED_FUSION=1` runs the shared expert in
the two routed-expert worker jobs for eligible single-token CPU decode.
See the [Qwen4 thermal performance plan](docs/QWEN4_TG_THERMAL_PERF_PLAN.md)
for the measurements.

`LFMX_SPIN_ITERS` sets how many times idle pool workers spin before sleeping.
The default is 250000 iterations for CPU work, capped at 2500 during GPU phases.
Set it to `0` to park workers immediately in both modes. Invalid values use the default.

Gemma-4 12B (`gemma-4-12B QAT UD-Q4_K_XL`) with hybrid `6P+2E` L2-clustered pool, `fused_add_rmsnorm_q8`, 64-token KV sharding, and GGUF repack eviction reaches **23.84 tok/s** on TG1024 MTP (`0c54e14`, `-t 0` on battery):

![Gemma TG1024 MTP 0c54e14](docs/bench/20261123_1340_tg1024_compare_gemma-4-12B_QAT_UD-Q4_K_XL_lfmolith-mtp-0c54e14_llama-vulkan-mtp-f2f85fb3_llama-sycl-mtp-f2f85fb3.png)

Experimental Gemma MTP assistant FFNs fuse CPU gate/up matvecs, GELU/SiLU and Q8
quantization into one worker-pool operation, with separate input/output scratch.
Enable with `LFMX_MTP_FUSED_FFN=1` (default off; `0` disables it). The immediate
TG1024 pair measured 23.15 tok/s baseline versus 21.39 with fusion, so it remains
opt-in rather than a claimed speedup.
Unsupported shapes, reference activations and GPU-routed execution retain their
existing paths. `run --mtp --profile` now reports assistant, assistant-head,
verification-trunk and verification-head times, plus verification batch sizes.
Profile timings include instrumentation overhead; assistant phase totals omit
post-projection and token selection. See [CPU fusion results](docs/bench/gemma_cpu_fusion_038c5fd/RESULTS.md).

![Gemma TG1024 CPU fusion experiment](docs/bench/20261121_0958_tg1024_compare_gemma-4-12B_QAT_UD-Q4_K_XL_lfmolith-mtp-038c5fd_llama-vulkan-mtp-f2f85fb3_llama-sycl-mtp-f2f85fb3.png)

Gemma TG1024 measurements on this branch found no consistent GPU-head gain:
three alternating runs gave median **17.47 tok/s** for the baseline and
**16.95 tok/s** with the GPU head. It therefore stays opt-in. See the
[measurements and reproduction notes](docs/bench/gemma_gpu_head_2e2ff48/RESULTS.md)
and the new comparison plot (GPU head enabled; llama.cpp traces are historical):

![Gemma TG1024 GPU-head experiment](docs/bench/20261121_0209_tg1024_compare_gemma-4-12B_QAT_UD-Q4_K_XL_lfmolith-mtp-2e2ff48_llama-vulkan-mtp-f2f85fb3_llama-sycl-mtp-f2f85fb3.png)

`serve --profile` enables decode-only MTP phase timing per request: complete
API boundaries, NextN trunk/head, selection, GDN replay/commit, cycle classes,
and client sampling/emission. Counters reset after prefill. Bonsai CPU FFN diagnostics also split grouped gate/up and down preparation
from pooled GEMM by batch size (1–16), with shapes and logical weight bytes.
Nested timings are
subsets of API totals and must not be added twice; profiling adds overhead.
`--no-profile` is the default. [Bonsai TG512 phase profile](docs/bench/bonsai_mtp_exact/phase_profile/RESULTS.md) attributes 82.6% of decode time to target verification and about 48.9% to target FFN projections; profiling overhead was approximately 0.95% in one bracketed comparison. The [detailed FFN split](docs/bench/bonsai_mtp_exact/ffn_profile/RESULTS.md) attributes 32.34% to gate/up pooled GEMM, 15.21% to down pooled GEMM, and only 1.39% to preparation.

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
| `src/model.c`, `src/model.h` | Architecture config (`lfm2`/`lfm3`, `qwen35`, `gemma4`, `inkling2`/`inkling2_loop`), layout verification, Prism Hadamard metadata, weight binding & GPU repacking |
| `src/quant.c`, `src/quant.h` | FP16, Q4_0 / Q4_1 / IQ4_NL / Q5_K / Q6_K / Q8_0 / Q8_K / PTQ1_0 formats and scalar / AVX2 / AVX-VNNI kernels |
| `src/gpu.c`, `src/gpu.cl`, `src/gpu.h` | Intel Level Zero runtime & OpenCL C kernels (INT8/FP16/PTQ1_0 XMX GEMM, Walsh-Hadamard + grouped GDN transform, fused Gate+Up+Act+Q8, ShortConv, GDN, RoPE, tiled FlashAttention, MoE/SiTU & rel-pos sink attention) |
| `src/pool.c`, `src/pool.h` | Hybrid futex/spin fork-join worker thread pool |
| `src/ops.c`, `src/engine.c` | Forward pass, hybrid CPU/GPU dispatch, sessions, exact ShortConv/GDN + KV checkpoints, sampler (`src/engine.h`, `src/engine_int.h`) |
| `src/vision.c`, `src/vision.h` | LFM3-VL and LightOnOCR vision encoders & PNG/JPEG/PNM image loader via `stb_image.h` (`--mmproj`) |
| `src/tok.c`, `src/tok.h` | GPT-2 byte-level BPE tokenizer (`lfm2` / `qwen2` / `gemma4` / `gpt4o` pre-tokenizers + special tokens) |
| `src/tools.c`, `src/tools.h`, `src/chat_fmt.h`, `src/gen_stream.c` | Read-only agentic tools (`read`, `glob_files`, `grep_files`), `<tool_call>` parser, ChatML / Gemma4 / Inkling-2 templates & think/tool stream helpers |
| `src/streamer.c`, `src/streamer.h` | Streaming terminal Markdown, `<think>`, and tool-call renderer |
| `src/chat_ui.c`, `src/cmd_bench.c`, `src/main.c` | CLI entrypoint, interactive ChatML REPL UI/worker, benchmarks & debug harnesses |
| `src/serve.c`, `src/serve_openai.c`, `src/serve.h` | OpenAI-compatible HTTP server & JSON/prompt codec (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) |
| `src/sbuf.h`, `src/vendor/` | Dynamic string builder and vendored single-header libraries (`stb_ds.h`, `stb_image.h`, `json.h`) |
| `src/synth.c`, `src/synth.h` | Synthetic GGUF writer (`full` and `tiny` layouts for tests and benchmarks) |
| `tools/bench_compare.py` | Sequentially benchmarks `lfmolith` vs `llama.cpp` (Vulkan & SYCL) and renders timestamped plots (`docs/bench/`) |
| `tools/plot_tps.py` | Long-running `pp` & `tg` telemetry runner and Altair plot generator (`docs/tps/`) |
| `tools/verify_sycl_oracle.py` | `llama.cpp` SYCL oracle logit/token verification (`tools/sycl_oracle.c`, `tools/sycl_diverge.c`), `gcov` coverage & drift plots (`docs/verify/`) |
| `tests/` | 13 C suites + Python tests (`test_layout`: 38, `test_quant`: 1,377,514, `test_gguf`: 102, `test_tok`: 65, `test_engine`: 1,813, `test_reference`: 6, `test_tools`: 517, `test_memtree`: 350, `test_streamer`: 1,301, `test_serve`: 135, `test_spec`: 380, `test_vision`: 131,106, `test_qwen4`: 341, Python: 3) |

## Contributing

Pull requests are currently disabled, as I don't have enough time for reviews and prefer managing new features directly. For small fixes (~20 LoC), feel free to paste the suggested change in an Issue or Discussion — if I apply it, I'll reference the thread in the commit. Please use Issues or Discussions for bug reports, ideas, and feature proposals.

Feel free to fork and experiment with the project! Just don't expect any long-term stability: this is all very experimental, and I have some strange ideas I want to try out here.

## Notes & License

* Vision encoding is supported for LFM3-VL and for LightOnOCR-3-4B through the OCR CLI. See [RESEARCH.md](RESEARCH.md), [docs/BENCH.md](docs/BENCH.md), and [docs/NOTES.md](docs/NOTES.md) for hardware research and architecture notes.
* Xenolith is MIT licensed (c) 2026 Simone Iacomino; no Xenolith source is copied here. The LFM3, Qwen3.5, and Gemma-4 weights remain under their respective model licenses.
