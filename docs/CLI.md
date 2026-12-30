# CLI & Runtime Reference

Complete option reference for `xellm chat` and shared runtime flags. Boolean flags support paired `--flag` / `--no-flag` (and `--flag=true|false`) forms. Run `xellm <command> --help` for subcommand-specific flags (`run`, `serve`, `ocr`, `download`, `bench`).

---

## Model & Hub Resolution

An existing local path always takes priority over Hugging Face lookup; a missing path ending in `.gguf` stays a local file error. Pass `OWNER/REPO[:QUANT]` (or `--hf`) to download or reuse cached Hub weights (`~/.cache/huggingface/hub`, overridable via `HF_HUB_CACHE`). Set `HF_TOKEN` for gated repos you can access.

| When you pass | `xellm` selects |
| --- | --- |
| `--spec` | The model's available drafter alongside n-gram lookup |
| `--mtp` or `--dspark` | The requested drafter from the same repo (embedded MTP needs no extra download) |
| `--image`, `ocr`, or `--with-vision` | The matching vision projector (`mmproj`) |
| `--hf-draft` or `--hf-mmproj` | Your explicit drafter or projector source instead of automatic selection |

| Option | Default | Description |
| --- | --- | --- |
| `--hf-model`, `--hf REPO[:QUANT]` | — | Force Hub repo lookup and optional quantization variant |
| `--hf-draft REPO[:QUANT]` | auto | Override Hub repo for MTP or DSpark drafter |
| `--hf-mmproj REPO[:QUANT]` | auto | Override Hub repo for vision projector |
| `--hf-file PATH` | auto | Exact GGUF filename inside the Hub repository |
| `--revision REV` | `main` | Hub branch, tag, or commit |
| `--offline` | off | Use cached Hugging Face files only (no network access) |

---

## Vision & Images

Larger images are downscaled (never upscaled) to fit `N×N` before encoding—`512` balances vision tokens and latency in chat, while `2048` preserves small text in OCR.

| Option | Default | Description |
| --- | --- | --- |
| `--with-vision` | off | Download/include the matching vision projector from Hub |
| `--mmproj FILE` | auto | Local vision encoder GGUF (auto-detected next to model if omitted) |
| `--image FILE` | — | Attach an image file at startup (repeatable in `chat`/`run`) |
| `--image-max-size N\|none` | `512` (`2048` in `ocr`) | Resize images to fit `N×N` preserving aspect ratio (`none`/`0` disables) |

---

## Chat, Tools & Reasoning

Write edits stay staged until `/diff`, `/approve`, or `/discard`; `--display` can be cycled live with `Ctrl+O`. `--think` accepts `off`, `on`, an effort level (`minimal`..`max` or `0%`–`100%`), or a token budget (`512`, `2k`).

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

---

## Speculative Decoding

`--spec` implies `--ngram`, `--mtp`, and `--dspark` with auto-discovery (`n-gram → MTP | DSpark`): n-gram runs first because lookup is near-zero cost and proposes longer windows on repeated passages, falling back to MTP or DSpark when no history match exists.

| Option | Default | Description |
| --- | --- | --- |
| `--spec` | off | Enable all available speculative methods (`--ngram` + `--mtp` + `--dspark`) |
| `--ngram` | off | Prompt-lookup n-gram drafting from token history (works on any model) |
| `--ngram-n INT` | `max(4, 2×K)` | N-gram match length (`K` = active drafter limit) |
| `--ngram-draft INT` | `max(4, ⌊1.5×K⌋)` | Max n-gram draft tokens per step (capped at 15) |
| `--mtp` | off (on for T-Qwen4 on AMD) | Enable Multi-Token Prediction (embedded NextN or companion `mtp-*.gguf`) |
| `--mtp-path FILE` | auto | Explicit companion MTP GGUF (implies `--mtp`) |
| `--mtp-draft INT` | `0` (model default) | Max MTP draft tokens per step |
| `--mtp-p-min FLOAT` | `-1` (auto) | Minimum top-1 probability to continue MTP drafting |
| `--dspark` | off | Enable DSpark DFlash drafting (auto-discovers `dspark-*.gguf`) |
| `--dspark-path FILE` | auto | Explicit companion DSpark GGUF (implies `--dspark`) |
| `--dspark-draft INT` | `0` (model default) | Max DSpark draft tokens per step |
| `--display-spec` | off | Highlight accepted speculative tokens in terminal output |

### Adaptive N-gram Lookup Windows

With n-gram lookup alone, `xellm` matches the last **4 tokens** and proposes up to **4 more**. When paired with MTP or DSpark, let `K` be the largest active drafter limit (capped at 15): match length defaults to `max(4, 2 × K)` and proposal length defaults to `max(4, floor(1.5 × K))`, capped at 15 tokens (e.g. `K = 4` → 8-token match, 6-token proposal). Override independently with `--ngram-n` and `--ngram-draft`.

---

## Sampling

`inherit` uses the model's GGUF presets; `off` disables that parameter.

| Option | Default | Description |
| --- | --- | --- |
| `--temp inherit\|off\|FLOAT` | `inherit` | Sampling temperature (`off`/`0` = greedy argmax) |
| `--top-k inherit\|off\|INT` | `inherit` | Top-K cutoff (`off`/`0` = disabled) |
| `--top-p inherit\|off\|FLOAT` | `inherit` | Nucleus Top-P cumulative probability (`off`/`1.0` = disabled) |
| `--min-p inherit\|off\|FLOAT` | `inherit` | Min-P probability threshold (`off`/`0.0` = disabled) |
| `--repeat-penalty inherit\|off\|FLOAT` | `inherit` | Repetition penalty (`off`/`1.0` = disabled) |
| `--repeat-last-n inherit\|off\|INT` | `inherit` | Window of recent tokens to penalize (`off`/`0` = disabled) |
| `--seed UINT64` | `1` | RNG seed for stochastic sampling |

---

## Engine, GPU & KV Cache

CPU runs token generation; the GPU handles prompt processing once a batch reaches `--gpu-min-n` tokens. `--kv-tq4` trades slight quality loss for ~3.9× smaller attention KV.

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
| `--mem-watch` | on (Linux) | Monitor weight residency via `mincore()` and selectively re-warm evicted weights (`--no-mem-watch` / `XELLM_MEM_WATCH=0` disables) |
| `--fp16` | off | Use unquantized float CPU activations instead of Q8 |
| `--act-f16` | on | GPU XMX FP16 activations with on-the-fly weight dequant |
| `--act-q8` | off | GPU XMX INT8 (`Q8_0`) DPAS activations |
| `--act-f32` | off | GPU XMX split-FP16 F32 activations |

### Persistent Prompt Cache Budget

Each cache directory starts with a **1 GiB** budget shared across models. Passing a positive `--kv-cache-max` (e.g., `xellm chat <model> --kv-cache-max 2G` or `xellm cache list --kv-cache-max 2G`) saves that limit in `index.bin` for future runs. Use `xellm cache list` / `xellm cache clear` to inspect or clear cached prefixes, and `--no-kv-cache` or `--kv-cache-max 0` to bypass disk caching for a single session.

---

## Server Options & Extensions

`xellm serve` exposes standard OpenAI endpoints (`/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/responses/input_tokens`, `/tokenize`, `/health`) over TCP (`--host`/`--port`) and optionally a local Unix domain socket (`--unix-socket PATH`). Standard OpenAI SSE streams remain untouched unless opted in:

- **`--unix-socket PATH`**: Listen on a Unix domain socket in addition to (or alongside) TCP.
- **`X-Xellm-Events: 1`** (or `"xellm_events": true` in request JSON): Opt-in named SSE telemetry on `/v1/chat/completions` — `xellm.progress` (`warmup`, `vis` resize/layer progress, `pp` with row-major image tile counts and `reason: "prompt"|"steer"`), `xellm.steered`, `xellm.stats`, plus per-delta `xellm_spec` tags when `display_spec` is enabled.
- **`GET`/`POST`/`PATCH /v1/xellm/session`**: Inspect startup RAM vs. `mmap` breakdown, backend info, and live-toggle runtime knobs (`spec`, `ngram`, `mtp`, `dspark`, `think`, `reasoning_budget`, `raw`, `display_spec`, sampling defaults); `POST /v1/xellm/session/undo` and `POST /v1/xellm/session/reset` rewind or clear the KV session.
- **`POST /v1/xellm/steer`** (`{"text": "..."}`): Queue a mid-turn steering note (`202 Accepted`) injected onto the live KV cache at the next safe boundary.
- **`POST /v1/xellm/cancel`**: Cancel an active generation cleanly (`finish_reason: "cancelled"` + `data: [DONE]`).
