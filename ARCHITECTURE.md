# ARCHITECTURE.md — lfmolith System Overview

High-level architecture of `lfmolith`, a standalone C11 + Intel Level Zero XMX LLM and vision inference engine.

## 1. Execution Model

`lfmolith` uses a **hybrid CPU + Intel Level Zero iGPU** pipeline over zero-copy Unified Shared Memory (`zeMemAllocHost` Host-Cached pointers):

- **Decode (`tg`, small batch)**: runs on CPU (AVX2 / AVX-VNNI + F16C) via a fork-join thread pool (`src/pool.c`) with per-lane `_Alignas(64)` barriers, hybrid PMU core discovery (`--cpu-list`), token-scoped `pool_enter`/`pool_leave` parking, and 3-stage waits (64× `_mm_pause` → `WAITPKG` `_umonitor`/`_umwait` C0.2 → `futex_wait`).
- **Prefill (`pp`, batch ≥ `gpu_min_n`) & Vision Encoding**: runs asynchronously on Intel Arc/Xe iGPUs via Level Zero immediate command lists + host-visible per-layer `ze_event_t` progress tracking.
- **Two-Module SPIR-V Split**:
  - `build/gpu_base.spv` (compiled with `-device xe-lp`): non-XMX elementwise, norms, FlashAttention, and vision kernels — runs on all Intel Xe iGPUs (Tiger/Rocket/Alder/Raptor Lake Xe-LP, Meteor Lake Xe-LPG, Arrow/Lunar/Panther/Nova Lake).
  - `build/gpu_xmx.spv` (compiled with `-device $(GPU_DEVICE)`, default `0x7d51`): systolic XMX DPAS GEMMs, grouped MoE, and XMX FlashAttention — loaded opportunistically (`g_ze.has_xmx`) with clean fallback when unavailable.
  - Build without GPU SDK via `make GPU=0`.

## 2. Module Map (`src/`)

| Layer | Files | Responsibility |
|---|---|---|
| **Model & Quant** | `gguf.{h,c}`, `model.{h,c}`, `arch_profile.c`, `quant.{h,c}` | GGUF v3 mmap loader, tensor-shape arch detection, 8/16-row weight repacking, AVX2/VNNI quantized dot/GEMM kernels (`Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `PTQ1_0`, `BF16`). |
| **Runtime Core** | `pool.{h,c}`, `arena.h`, `engine.{h,c}`, `engine_int.h`, `ops.c`, `dspark.{h,c}` | Fork-join `WAITPKG` thread pool, `lfm_arena` dry-run/alloc bump arena, unified `lfm_engine_cfg`, declarative `g_arch_ops[]` forward/MTP dispatch, KV/conv/GDN/QSA state & exact checkpoints, speculative decoding (DSpark, MTP NextN/Gemma, n-gram). |
| **GPU Backend** | `gpu.{h,c}`, `src/cl/*.cl`, `src/cl/*.tmpl.cl`, `tools/gen_cl.py` | Declarative `LFM_GPU_KERNELS(X)` X-macro registry, `ZE_LAUNCH_B` macros, stdlib Python `.tmpl.cl` kernel codegen into `build/gen/`. |
| **Vision** | `vision.{h,c}`, `src/cl/vision*.cl`, `ocr_output.{h,c}`, `terminal_image.{h,c}` | LFM3-VL and Qwen3.5/LightOnOCR encoders (CPU + XMX GPU with bidirectional XMX FlashAttention), bicubic/Qwen preprocessing, terminal image protocols & OCR Markdown sidecars. |
| **Composable Pipeline** | `gen_stream.{h,c}`, `chat_fmt.h`, `streamer.{h,c}`, `tok.{h,c}`, `sbuf.h` | `lfm_gen_runner` (shared decode + spec loop emitting `lfm_gen_ev`), pure zero-ANSI `lfm_stream_parser` (emitting `lfm_parse_event` ADT to pluggable `lfm_parse_sink`s), pretty & overlay-only `--raw` terminal renderers. |
| **Agentic & Frontends** | `tools.{h,c}`, `memtree.{h,c}`, `main.c`, `cli_opts.h`, `chat_ui.c`, `serve.{h,c}`, `serve_openai.{h,c}`, `cmd_bench.{h,c}` | Explicit `lfm_tools_ctx` + `g_tool_table[]` (confined workspace `read`/`edit`/`write_file`/`glob`/`grep` + `memtree` branching & `rewind`), declarative `g_cli_opts[]` CLI/help table, interactive chat REPL, OpenAI-compatible HTTP/SSE server, `bench` & `debug tps`. |

## 3. Composable Generation & Streaming Pipeline

```
  lfm_forward / lfm_forward_spec (engine.c + ops.c + gpu.c)
                         │
                         ▼
         lfm_gen_runner (gen_stream.c)
         • DSpark -> MTP -> n-gram draft, verify & rollback
         • emits tagged-union ADT: lfm_gen_ev (TOKEN / SPEC_ACCEPT / STOP)
                         │
                         ▼
         lfm_stream_parser (gen_stream.c)   [zero ANSI, zero I/O]
         • lfm_chat_fmt tag state machine (<think>, <|channel>, <tool_call>)
         • emits tagged-union ADT: lfm_parse_event -> lfm_parse_sink
           ┌─────────────┼─────────────┬─────────────┐
           ▼             ▼             ▼             ▼
    sink_term_pretty  sink_term_raw  serve.c SSE   cmd_bench / ocr
    (markdown/cards)  (SGR overlay)  (OpenAI JSON) (CSV / Markdown)
```

## 4. Supported Model Architectures

| `lfm_arch` | Models | Layer Mix | Speculative / Multimodal |
|---|---|---|---|
| `ARCH_LFM2` | LFM2, LFM3-1.7B, LFM3-VL-2B, Bonsai-2.5-27B (`PTQ1_0` + Hadamard) | Short conv + GQA attention (SWA/global) | N-gram, Bonsai NextN MTP, LFM3-VL GPU vision |
| `ARCH_GEMMA4` | Gemma-4 12B / 26B-A4B | SWA + global GQA attention, softcap | Gemma-4 Assistant MTP, n-gram |
| `ARCH_QWEN35` | Qwen3.5, LightOnOCR-3-4B | Gated DeltaNet (GDN) + GQA | Qwen3.5 NextN MTP, LightOnOCR GPU vision |
| `ARCH_INKLING2` / `_LOOP` | Inkling-2 Mini | Residual-bank mixing, conv, relative attn, MoE | DSpark / n-gram |
| `ARCH_QWEN4EXP` | Qwen4-35B-A3B | Hyper-Connections (HC), PLE, GDN + QSA sparse attn, 256-expert MoE + Q8_0 shared expert | Qwen4 NextN MTP, n-gram |
