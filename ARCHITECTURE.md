# ARCHITECTURE.md — xellm System Overview

High-level architecture of `xellm`, a standalone C11 + Intel Level Zero XMX LLM and vision inference engine.

## 1. Execution Model

`xellm` uses a **hybrid CPU + Intel Level Zero iGPU** pipeline over zero-copy Unified Shared Memory (`zeMemAllocHost` Host-Cached pointers):

- **Decode (`tg`, small batch)**: runs on CPU (AVX2 / AVX-VNNI + F16C) via a fork-join thread pool (`src/core/pool.c`) with per-lane `_Alignas(64)` barriers, hybrid PMU core discovery (`--cpu-list`), token-scoped `pool_enter`/`pool_leave` parking, and 3-stage waits (64× `_mm_pause` → `WAITPKG` `_umonitor`/`_umwait` C0.2 → `futex_wait`).
- **Prefill (`pp`, batch ≥ `gpu_min_n`) & Vision Encoding**: runs asynchronously on Intel Arc/Xe iGPUs via Level Zero immediate command lists + host-visible per-layer `ze_event_t` progress tracking.
- **Two-Module SPIR-V + Native `ngen` Split**:
  - `build/gpu_base.spv` (compiled with `-device xe-lp`): non-XMX elementwise, norms, FlashAttention, and vision kernels — runs on all Intel Xe iGPUs (Tiger/Rocket/Alder/Raptor Lake Xe-LP, Meteor Lake Xe-LPG, Arrow/Lunar/Panther/Nova Lake).
  - `build/gpu_xmx.spv` (compiled with `-device $(GPU_DEVICE)`, default `0x7d51`): systolic XMX DPAS GEMMs, grouped MoE, and XMX FlashAttention — loaded opportunistically (`g_ze.has_xmx`) with clean fallback when unavailable.
  - Native `ngen` binaries (`tools/gen_ngen_*.cpp` → `Q4_0`/`Q4_1`/`Q4_K`, `PTQ1_0`, opt-in `Q8_0`): zero-SLM XeHPG DPAS kernels for Arc 140T (`0x7d51`), bypassing OpenCL register spills on compute-bound prefill.
  - Build without GPU SDK via `make GPU=0`.

## 2. Directory Tree (`src/`)

The [inference walkthrough](docs/INFERENCE.md) follows a request through these modules and describes resource ownership. The [model guide](docs/ADDING_A_MODEL.md) covers extension points.

| Directory | Entry points and responsibilities |
|---|---|
| `src/core/` | `gguf.c` maps files. `model.c`, `model_plan.c` and `model_repack.c` bind weights. `quant*.c`, `ops_*.c` and `pool.c` implement compute. `arena.h` shares scratch sizing and allocation. |
| `src/core/` runtime | `engine.c` owns execution, `engine_config.c` resolves settings and `engine_profile.c` reports timings. `session.c` owns sequence state and checkpoints. `mtp.c`, `dspark.c` and `gen_stream.c` handle speculative decoding and generation. `mem_watch.c` monitors weight residency (`mincore`) and selectively re-warms evicted weights. |
| `src/core/` cache | `kv_cache.c` matches and splits prefixes and evicts least-recently-used leaves. `kv_cache_io.c` encodes node payloads. `kv_cache_store.c` owns locking, paths and manifest persistence. `kv_tq4.c` implements optional 4-bit key/value storage. |
| `src/models/` | `registry.c` binds architecture profiles to forward and prediction hooks. `common/` shares chat formatting and GPU expert dispatch. `gemma4/`, `qwen35/`, `inkling2/` and `qwen4/` contain model code. Qwen4 separates residual mixing and embeddings (`qwen4_ops.c`), sparse attention (`qwen4_qsa.c`) and mixture of experts (`qwen4_moe.c`). |
| `src/gpu/` | `gpu_core.c` manages Level Zero, shared memory and synchronization. `gpu_dispatch*.c` launch kernels from `cl/`. Generated OpenCL sources and CPU stubs go in `build/gen/`. |
| `src/amd/` | HIP engines for AMD RDNA3 iGPUs. `qwen4.hip.cpp` runs Qwen4-35B-A3B with T-Qwen4 weights and is built as `bin/libxellm_amd.so`; `backend.c` loads that library with `dlopen` when a model needs it, checks the GGUF and describes it to the engine, keeps the state copies that sessions rewind to, and stores how often each expert was used. `backend.h` is the only header the core uses; `core/amd_session.c` maps engines, sessions and checkpoints onto it. `amd.hip.cpp` runs Ternary Bonsai 27B and is still stand-alone. `amd_common.hip.h` holds what both share. |
| `src/vision/` | `image.c` decodes input, `preprocess.c` resizes and normalizes it, and `vision.c` loads projectors. `vision_cpu.c` coordinates encoding and runs CPU operators. `vision_gpu.c` implements GPU encoding. |
| `src/agent/` | `memtree.c` manages conversation branches and checkpoints. `tools/` contains the tool registry, parsers, virtual file system, diffs and individual operations. |
| `src/ui/` | `chat.c` and `slash.c` drive the REPL. `chat_worker.c` coordinates generation with `chat_prefill.c`, `chat_tools.c` and `chat_events.c`. `streamer.c`, `md.c`, `md_terminal.c`, `md_think.c` and `tool_card.c` render output. `live_tui.c`, `term.c`, `terminal_image.c` and `ocr_output.c` handle the display. |
| `src/serve/` | `serve.c` handles generation, `serve_http.c` handles sockets and routing, and `serve_openai.c` converts between JSON and model prompts. |
| `src/hf/` | Optional download support. `catalog.c` pins compatible files. `resolve.c` queries the Hub. `http.c` uses OpenSSL for TLS and vendored picohttpparser for response headers and chunk decoding. `store.c` manages resumable files and snapshots. |
| `src/cli/` | `main.c` holds the command descriptors, dispatch and diagnostics. `cli_opts.c` uses command masks for validation and help. `cli_runtime.c` shares setup. `cmd_*.c` implement run, OCR, serve, logits, benchmarks, cache and debug commands. |

The Makefile tracks header dependencies with compiler-generated dependency files. Changes to compiler flags, GPU mode, target device or revision update separate configuration files in `build/`. A mode switch recompiles the GPU sources and version display. The three generated OpenCL files share one grouped rule.

### Hub downloads

The CLI owns the optional `cli → hf` dependency. Only CLI startup resolves remote inputs. The server accepts local model paths after resolution and never invokes the downloader on an API request. Interactive `chat` and `download` share the picker when no model is given. Both prioritize cached variants and filter locally. After a typing pause, a single cancellable worker searches the Hub and the CLI appends unique results. `download_picker.c` supplies choices to `ui/download_ui.c`. The same renderer supports the offline `bin/download-mock` tool.

`cmd_download.c` runs up to two file workers and renders their atomic progress counters on the main thread. Before fetching the payload, `gguf_open_prefixes` maps bounded shard prefixes. It validates offsets against the declared full sizes and returns descriptors with null data pointers to `xellm_plan_from_tensors`. Full loading still goes through `gguf_open`. A per-blob lock covers rehashing, range requests and verified publication. The picker and resolver select one revision for all shards. An unpinned request prefers the catalog revision, then a complete compatible revision recorded in the catalog if already cached. The model files live in the Hub cache, independent of the inference KV cache.

### Persistent cache budget

The version 4 `index.bin` header stores the directory-wide byte limit alongside the entry count and code hash. Node payloads still use version 3. Writers read the budget under the directory lock before eviction, so an older process cannot restore its previous setting. A missing budget defaults to 1 GiB. Clearing entries or invalidating a stale code hash preserves the limit from a valid version 4 header.

## 3. Module Dependency DAG

```
                 cli  (root entrypoint & subcommands)
          ┌───────┼────────┬──────────┬──────────┐
          ▼       ▼        ▼          ▼          ▼
        serve     ui    vision      agent      models
          │    ┌──┴──┐     │          │          │
          │    ▼     ▼     │          │          │
          └──►agent vision │          │          │
          │    │     │     │          │          │
          └────┴─────┴─────┴──────────┴──────────┘
                           │
                           ▼
                         core ◄──► gpu (leaf quant.h / gguf.h only)
```

`core/` has zero `#include` edges into `models/` (dispatching through `xellm_model_spec` in `core/model_spec.h`), `ui/` has zero dependencies on `cli/` (configured via `xellm_chat_cfg`), and `agent/` has zero dependencies on `models/`.

## 4. Composable Generation & Streaming Pipeline

```
  xellm_forward / xellm_forward_spec (core/engine.c + models/ + gpu/)
                         │
                         ▼
         xellm_gen_runner (core/gen_stream.c)
         • n-gram -> DSpark -> MTP, verify & rollback
         • emits tagged-union ADT: xellm_gen_ev (TOKEN / SPEC_ACCEPT / STOP)
                         │
                         ▼
         xellm_stream_parser (core/gen_stream.c)   [zero ANSI, zero I/O]
         • xellm_chat_fmt tag state machine (<think>, <|channel>, <tool_call>)
         • emits tagged-union ADT: xellm_parse_event -> xellm_parse_sink
           ┌─────────────┴─────────────┐
           ▼                           ▼
    ui/streamer.c                serve/serve.c
    (Markdown or raw)            (JSON or OpenAI SSE)
```

The runner takes the first nonempty draft from the enabled methods. Text generation in `run` and `chat` supports n-gram lookup for every architecture. The server configures one learned drafter and leaves lookup disabled.

The chat worker handles tool calls separately in `chat_tools.c` and publishes UI events via `chat_events.c`. The `run` and `debug tps` commands consume generation events directly. The `bench` command times forward calls on synthetic token IDs.

## 5. Supported Model Architectures

| `xellm_arch` | Models | Layer Mix | Speculative / Multimodal |
|---|---|---|---|
| `ARCH_LFM2` | LFM2, LFM3-1.7B, LFM3-VL-2B | Short conv + GQA attention (SWA/global) | N-gram, LFM3-VL GPU vision |
| `ARCH_GEMMA4` | Gemma-4 (dense, e.g. 12B) | SWA + global GQA attention, softcap | Gemma-4 Assistant MTP, n-gram, `gemma4uv` vision |
| `ARCH_QWEN35` | Qwen3.5 (dense, up to 64L), LightOnOCR-3-4B, Bonsai-2.5-27B (`PTQ1_0` + Hadamard) | Gated DeltaNet (GDN) + GQA | Qwen3.5 / Bonsai NextN MTP, n-gram, `qwen3vl_merger` GPU vision + M-RoPE (chat & OCR) |
| `ARCH_INKLING2` / `_LOOP` | Inkling-2 Mini | Residual-bank mixing, conv, relative attn, MoE | DSpark, n-gram, `inkling2v` GPU vision |
| `ARCH_QWEN4EXP` | Qwen4-35B-A3B | Hyper-Connections (HC), PLE, GDN + QSA sparse attn, 256-expert MoE + Q8_0 shared expert | Qwen4 NextN MTP, n-gram, `qwen3vl_merger` GPU vision + M-RoPE |
