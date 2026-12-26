# SERVE_PROTOCOL_PLAN.md — HTTP Server Sessions, Telemetry, Tiled Progress & Steering

Status: **plan only, not implemented.**

## Goal

Upgrade `xellm serve` (`src/serve/`) so that external OpenAI clients continue to work untouched while a first-party client (future Go `bubbletea`/`lipgloss` coding agent, ACP adapter, or web UI) gets **1-to-1 feature parity with `xellm chat`**—including live runtime toggles, exact `/undo`, startup memory stats, per-token speculation highlighting, tiled image prefill progress, and mid-turn thinking-injection steering.

---

## 1. `picohttpparser` + Two-Thread Control/Inference Split (`src/serve/`)

- Replace the manual `sscanf`/`strstr` HTTP request parsing in `src/serve/serve_http.c` with the already-vendored `src/vendor/picohttpparser.h` (`phr_parse_request`) for clean case-insensitive header parsing (`X-Xellm-Events`, `X-Xellm-Session`, `Content-Length`, `Authorization`).
- Split `xellm_serve_run` into two POSIX threads (zero new dependencies; no C coroutine/async libs):
  - **HTTP listener / control thread (`poll()`):** accepts TCP (`--host/--port`) and optional Unix domain socket (`--unix-socket PATH`) connections; immediately serves non-blocking control endpoints (`/health`, `/v1/models`, `/v1/xellm/session*`, `/v1/xellm/steer`, `/v1/xellm/cancel`) even while inference is busy.
  - **Inference worker thread (single active slot):** owns `xellm_engine` / KV cache and checks atomic `cancel_req` + a mutex-guarded steering queue between prefill chunks and decode steps.
- Update CORS headers to allow `PATCH` and `X-Xellm-Events, X-Xellm-Session`.

---

## 2. Sessions, Startup Metadata & Live Controls (`/v1/xellm/session`)

Maintain a lightweight server session state (`"default"`, or created via `POST /v1/xellm/session` and selected via `X-Xellm-Session` header or JSON field).

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/xellm/session` | Active status, KV `pos`/`ctx`, model/vision metadata, **startup RAM vs. `mmap` breakdown** (layers, output head, MTP, PLE, MoE active/cold) + backend info (`vnni+xmx-f16a`, threads), and current flags (`spec`, `ngram`, `mtp`, `dspark`, `think`, `reasoning_budget`, `raw`, `display_spec`, sampling defaults). |
| `PATCH /v1/xellm/session` | Live-toggle runtime knobs (`spec`, `ngram`, `mtp`, `dspark`, `think`, `reasoning_budget`, `raw`, `display_spec`, sampling defaults) applied safely on the next turn (or immediately for `spec`). |
| `POST /v1/xellm/session/undo` | Exact KV + conversation checkpoint rewind to the previous turn without re-prefilling. |
| `POST /v1/xellm/session/reset` | Clear session conversation and KV cache back to system prompt. |
| `POST /v1/xellm/cancel` | Set atomic cancel flag; active SSE stream finishes cleanly with `finish_reason: "cancelled"` + `data: [DONE]`. |

---

## 3. Unified Opt-In SSE Telemetry & Tiled Image Progress (`X-Xellm-Events: 1`)

`/v1/chat/completions` stays 100% standard OpenAI SSE when `X-Xellm-Events` is absent. When `X-Xellm-Events: 1` (or `"xellm_events": true`) is passed, emit named SSE events from a single unified progress callback wired into `xellm_session`:

- **`event: xellm.progress` (`phase: "warmup"` / `"eviction"`):**
  ```json
  {"phase":"warmup","done_mb":8192,"total_mb":16384}
  ```
- **`event: xellm.progress` (`phase: "vis"`):** includes resize/grid metadata for 1-to-1 chat parity:
  ```json
  {"phase":"vis","image_index":0,"orig_w":1450,"orig_h":590,"scaled_w":512,"scaled_h":224,"grid_w":16,"grid_h":7,"tokens":112,"layer":12,"layers":24,"elapsed_ms":180}
  ```
- **`event: xellm.progress` (`phase: "pp"`):** unified across initial prompts, tool results, and steering injections (`reason: "prompt" | "steer"`). Whenever a chunk overlaps an encoded image's `[tok_start, tok_end)` span, attach exact tile progress for a row-major tiled fade-in UI effect:
  ```json
  {"phase":"pp","reason":"prompt","done":128,"total":512,"tok_s":410.2,"image":{"index":0,"grid_w":16,"grid_h":7,"tiles_done":96,"tiles_total":112}}
  ```
- **`event: xellm.stats` (turn end):** exact footer telemetry (`pp_tok`, `pp_tps`, `tg_tok`, `tg_tps`, `ngram`/`mtp`/`dspark` accepted/attempted, `ctx_used`, `ctx_max`).
- **Per-token `--display-spec`:** when `display_spec` is enabled on the session, attach `"xellm_spec": "ngram" | "mtp" | "dspark"` on accepted speculative delta chunks.
- **`--raw` mode:** when `"raw": true`, bypass server-side `<think>` / tool-call extraction and stream raw model tokens verbatim.

*(Client-owned concerns that stay outside the server: Markdown rendering, `Ctrl+O` display density, `Ctrl+V` clipboard, `/diff` + `/approve` workspace tools, and `memtree`.)*

---

## 4. Mid-Turn Thinking-Injection Steering (`POST /v1/xellm/steer`)

- `POST /v1/xellm/steer` (`{"text": "..."}`) appends to the session's mutex-guarded steering queue (`202 Accepted`).
- At the next safe boundary (newline/clause end inside `<think>`, or immediately if outside `<think>`), the worker:
  1. Formats and tokenizes the steering note (e.g. `\n[User note: ...]\n`) and feeds it through the **same unified `xellm_session` prefill + `xellm.progress` (`phase: "pp", reason: "steer"`) pipeline** onto the live KV cache.
  2. Emits `event: xellm.steered` (`{"text": "...", "tokens": N}`) and resumes streaming tokens on the same SSE response.
- Keep `/v1/responses` out of scope for now (existing `/v1/responses/input_tokens` stays as-is).

---

## 5. Verification

- Add unit tests in `tests/test_serve.c` covering:
  - `picohttpparser` header/request parsing (`X-Xellm-Events`, `X-Xellm-Session`, `PATCH`).
  - `GET`/`PATCH /v1/xellm/session`, `/undo`, `/reset`, and `raw` mode.
  - Concurrent `POST /v1/xellm/cancel` and `POST /v1/xellm/steer` during an active SSE stream.
  - `xellm.progress` (`vis` resize metadata, `pp` image tile coordinates, `reason: "steer"`) and `xellm.stats` payloads.
- Verify `make check`, `make GPU=0 bin/xellm`, and `make HF=0 bin/xellm`, and document new flags/endpoints in `docs/CLI.md` and `README.md`.
