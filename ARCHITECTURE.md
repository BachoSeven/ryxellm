# ARCHITECTURE.md — xellm System Overview

High-level architecture of `xellm`, a standalone C11 + Intel Level Zero XMX LLM and vision inference engine.

## 1. Execution Model

`xellm` uses a **hybrid CPU + Intel Level Zero iGPU** pipeline over zero-copy Unified Shared Memory (`zeMemAllocHost` Host-Cached pointers):

- **Decode (`tg`, small batch)**: runs on CPU (AVX2 / AVX-VNNI + F16C) via a fork-join thread pool (`src/core/pool.c`) with per-lane `_Alignas(64)` barriers, hybrid PMU core discovery (`--cpu-list`), token-scoped `pool_enter`/`pool_leave` parking, and 3-stage waits (64× `_mm_pause` → `WAITPKG` `_umonitor`/`_umwait` C0.2 → `futex_wait`).
- **Prefill (`pp`, batch ≥ `gpu_min_n`) & Vision Encoding**: runs asynchronously on Intel Arc/Xe iGPUs via Level Zero immediate command lists + host-visible per-layer `ze_event_t` progress tracking.
- **Two-Module SPIR-V Split**:
  - `build/gpu_base.spv` (compiled with `-device xe-lp`): non-XMX elementwise, norms, FlashAttention, and vision kernels — runs on all Intel Xe iGPUs (Tiger/Rocket/Alder/Raptor Lake Xe-LP, Meteor Lake Xe-LPG, Arrow/Lunar/Panther/Nova Lake).
  - `build/gpu_xmx.spv` (compiled with `-device $(GPU_DEVICE)`, default `0x7d51`): systolic XMX DPAS GEMMs, grouped MoE, and XMX FlashAttention — loaded opportunistically (`g_ze.has_xmx`) with clean fallback when unavailable.
  - Build without GPU SDK via `make GPU=0`.

## 2. Directory Tree (`src/`)

More nesting ↔ more specialized code; shared primitives live in `core/`, `models/common/`, and `agent/tools/`, while per-model directories contain only architecture-specific extensions:

| Directory | Files | Responsibility |
|---|---|---|
| `src/core/` | `gguf.{h,c}`, `model{,_plan,_repack}.c`, `model_spec.h`, `quant{,_gemm,_repack}.c`, `quant_*.tmpl.inc`, `pool.{h,c}`, `arena.h`, `engine.c`, `session.c`, `mtp.{h,c}`, `ops_{mm,attn,conv,gdn}.c`, `kv_tq4.{h,c}`, `kv_cache.{h,c}`, `dspark.{h,c}`, `tok.{h,c}`, `gen_stream.{h,c}`, `chat_fmt.h`, `sbuf.h`, `stb_impl.c`, `synth.{h,c}` *(tests/tools only)* | GGUF v3 mmap loader, weight repacking, `xellm_model_spec` dispatch interface, AVX2/VNNI quantized kernels, `WAITPKG` thread pool, `xellm_arena` scratch allocator, forward/session/MTP/checkpoint runtime, ShortConv/GDN/attn/MM ops, TurboQuant 4-bit KV (`--kv-tq4`), prefix-trie LRU on-disk KV cache (`--kv-cache`), DSpark, BPE tokenizer, composable `xellm_gen_runner`, and zero-ANSI `xellm_stream_parser`. |
| `src/models/` | `registry.c` + `common/{chat_base,moe_gpu}.{h,c}` + `{gemma4,qwen35,inkling2,qwen4}/` | Declarative `g_model_specs[]` unifying architecture profiles & forward/MTP ops (`registry.c`); shared ChatML & async-MoE helpers in `common/`; per-model forward, ops, MTP, and format tweaks with local headers (`gemma4/gemma4.{h,c}`, `qwen35/qwen35.{h,c}`, `qwen4/qwen4{,_ops,_fwd,_fmt}.{h,c}`, `inkling2/inkling2{,_ops,_fwd,_fmt}.{h,c}`). |
| `src/gpu/` | `gpu.h`, `gpu_core.c`, `gpu_dispatch{,_ext}.c`, `cl/*.cl`, `cl/*.tmpl.cl` (+ `tools/gen_cl.py`, `tools/gen_gpu_stubs.py`) | Level Zero lifecycle/USM/sync (`gpu_core.c`), `XELLM_GPU_KERNELS(X)` + `ZE_LAUNCH_B` dispatch (`gpu_dispatch*.c`), OpenCL C kernels & `.tmpl.cl` templates compiled into `build/gen/` (depends only on leaf `quant.h`/`gguf.h`). |
| `src/vision/` | `vision.{h,c}`, `vision_gpu.c` | LFM3-VL and Qwen3.5/LightOnOCR encoders (CPU + Intel Arc XMX GPU bidirectional FlashAttention) & bicubic/Qwen preprocessing (100% UI-free). |
| `src/agent/` | `memtree.{h,c}` + `tools/{tools,vfs,diff,parse,gemma4_dsl,read,write,edit,glob,grep,mem_tools}.c` | Branching conversation `memtree` (`rewind`/`mem_read`/`mem_grep`/`mem_checkpoint`), declarative `g_tool_schemas[]` & `g_tool_table[]`, Gemma-4 tool-call DSL parser, explicit `xellm_tools_ctx` + `xellm_vfs`, word-level diffs, one small `.c` per tool. |
| `src/ui/` | `term.{h,c}`, `md.c`, `tool_card.c`, `streamer.{h,c}`, `streamer_int.h`, `chat_ui.h`, `chat_int.h`, `slash.c`, `live_tui.c`, `chat.c`, `chat_worker.c`, `debug_ui.c`, `terminal_image.{h,c}`, `ocr_output.{h,c}` | Isolated terminal primitives, Markdown renderer, tool/rewind cards, pretty & overlay-only `--raw` stream sinks, slash commands & readline completion, interactive REPL (`xellm_chat_cfg`), terminal image previews & OCR Markdown output (0 `cli` dependencies). |
| `src/serve/` | `serve.{h,c}`, `serve_http.c`, `serve_openai.{h,c}` | OpenAI-compatible HTTP/SSE server, socket/routing layer, and JSON/prompt codec. |
| `src/cli/` | `main.c`, `cli_opts.{h,c}`, `cli_runtime.c`, `cmd_bench.{h,c}`, `cmd_cache.{h,c}` | Declarative `g_cli_opts[]` option parser & per-subcommand help, shared CLI/session runtime helpers (`cli_runtime.c`), CLI entrypoints, `bench`, `cache` (`list`/`clear`), & `debug tps`. |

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
         • DSpark -> MTP -> n-gram draft, verify & rollback
         • emits tagged-union ADT: xellm_gen_ev (TOKEN / SPEC_ACCEPT / STOP)
                         │
                         ▼
         xellm_stream_parser (core/gen_stream.c)   [zero ANSI, zero I/O]
         • xellm_chat_fmt tag state machine (<think>, <|channel>, <tool_call>)
         • emits tagged-union ADT: xellm_parse_event -> xellm_parse_sink
           ┌─────────────┼─────────────┬─────────────┐
           ▼             ▼             ▼             ▼
    ui/streamer.c    ui/streamer.c  serve/serve.c  cli/cmd_bench.c
    (pretty md/card) (--raw SGR)    (OpenAI SSE)   (CSV / OCR)
```

## 5. Supported Model Architectures

| `xellm_arch` | Models | Layer Mix | Speculative / Multimodal |
|---|---|---|---|
| `ARCH_LFM2` | LFM2, LFM3-1.7B, LFM3-VL-2B | Short conv + GQA attention (SWA/global) | N-gram, LFM3-VL GPU vision |
| `ARCH_GEMMA4` | Gemma-4 (dense, e.g. 12B) | SWA + global GQA attention, softcap | Gemma-4 Assistant MTP, n-gram |
| `ARCH_QWEN35` | Qwen3.5 (dense, up to 64L), LightOnOCR-3-4B, Bonsai-2.5-27B (`PTQ1_0` + Hadamard) | Gated DeltaNet (GDN) + GQA | Qwen3.5 / Bonsai NextN MTP, n-gram, LightOnOCR GPU vision |
| `ARCH_INKLING2` / `_LOOP` | Inkling-2 Mini | Residual-bank mixing, conv, relative attn, MoE | DSpark, n-gram |
| `ARCH_QWEN4EXP` | Qwen4-35B-A3B | Hyper-Connections (HC), PLE, GDN + QSA sparse attn, 256-expert MoE + Q8_0 shared expert | Qwen4 NextN MTP, n-gram |
