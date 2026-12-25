# Resumable Hugging Face downloads

Build with `make HF=1` to require OpenSSL or `make HF=0` to omit network support. The default detects it automatically. To try the terminal UI without downloading anything, run `make bin/download-mock`, then `bin/download-mock --picker`. Use `--single`, `--snapshot` or `--seconds 60` to vary the simulation.

## CLI

```sh
xellm download
xellm download LiquidAI/LFM3-VL-2B-GGUF --dry-run
xellm download LiquidAI/LFM3-VL-2B-GGUF:QAD-Q4_0 --with-vision
xellm chat unsloth/gemma-4-12B-it-qat-GGUF --spec
xellm chat --hf-model unsloth/Inkling-2-Mini-GGUF --dspark
xellm download unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS
```

- `download` prints the local path of the first shard to stdout. Send progress, speed, resumed bytes, retry delays and diagnostic messages to stderr. Press `q` to pause and exit. Ctrl-C also preserves progress and exits with status 130. Both print the full command to resume. No daemon or background queue.
- `--dry-run` shows pinned revisions, files, sizes, saved bytes and remaining bytes. Use `--revision` for a branch, tag or commit, and `--hf-file` for an exact repository path instead of a quantization.
- `--hf-model` and its alias `--hf` explicitly select a model. An existing positional path wins over implicit Hub lookup. A missing `.gguf` path remains local. The other missing model paths are interpreted as Hub identifiers.
- `--spec`, `--mtp` and `--dspark` infer the preferred draft weights from the model repository. Use `--hf-draft OWNER/REPO[:QUANT]` or a local `--mtp-path` or `--dspark-path` for an override. The projector follows `--image`, `ocr` or `--with-vision`. Override it with `--hf-mmproj OWNER/REPO[:QUANT]` or a local `--mmproj`. An exact remote source can also be spelled `OWNER/REPO@COMMIT/path/to/file.gguf`.
- `--offline` requires cached inputs. Only CLI inputs can request a download.

## Inline picker for `xellm chat` and `xellm download`

In both commands, list downloaded models and their downloaded quantizations first. Mark a variant **Downloaded** only when all shards and required files are cached. Confirm with **Start chat** or **Download and start chat** depending on the selected files. List resumable transfers between cached models and the remaining presets.

Open a compact panel at the current prompt when no repository is supplied and stdin and stderr are interactive. Keep earlier terminal output visible. Redraw the same rows as the user progresses through **Model → Quantization → Extras**. Show prior choices in the title. Use stderr for the panel so `MODEL=$(xellm download)` still captures just the final path. With an explicit repo, never prompt. Without a usable terminal and without a repo, print one usage example and exit with a usage error.

### 1. Pick a model

```text
Download   1/3   Model
Find a model…  Type to search the catalog and Hugging Face

› LFM3-VL 2B             Downloaded · Q4_K_M · LiquidAI · Vision
  LFM3 1.7B                                 Available · LiquidAI
  Gemma 4 12B IT QAT                   Available · unsloth · MTP
  Qwen3.5 9B MTP              Available · unsloth · MTP included
  Inkling 2 Mini                    Available · unsloth · DSpark
… more

↑↓ Move  Enter Choose  Esc Cancel
```

- Show a built-in catalog immediately, even on a slow connection. One row per model and size. Start with the working picks in the survey. Keep entries without a usable variant out of the recommended list. Show partial jobs under **Resume** with the exact variant and saved progress. Selecting one restores its pinned choices and opens the final review.
- Filter locally by name, family, size or publisher. Show the recommended source beside the name. Prefer the original publisher when its GGUF works, then the project-tested conversion. For example, use LiquidAI for LFM3 and Unsloth for Gemma QAT. Expose alternate sources on the same step, including both Inkling repos. Keep their quants and extras separate.
- Append Hub matches to the same list after at least two characters and a 350 ms pause. Cancel obsolete searches and restore the presets on clearing the query. Query the Hub models API for GGUF repos matching the text, restrict results to known families and deduplicate by repo ID. Keep curated sources first. Never infer compatibility from a name or download count. External search results are labeled unverified and get a header check after explicit selection. Search failure leaves the local catalog usable.
- Read curated metadata directly from the pinned C catalog. Fetch the file listing on Enter for an external repo. Show a cancellable loading row and inline retry on failure. Browsing the catalog sends no requests. Offline mode uses cached listings and complete files only.

#### Anonymous Hub access

Public, ungated repositories work without login or an API key. On 2026-12-19 an anonymous probe of `LiquidAI/LFM3-VL-2B-GGUF` completed the following sequence with no cookies or Authorization header.

| Request | Observed result |
|---|---|
| [Search GGUF repos](https://huggingface.co/api/models?search=LFM3-VL-2B&filter=gguf&limit=5) | 200, five matches including LiquidAI |
| `GET /api/models/{repo}/revision/main` | 200, full commit SHA |
| `GET /api/models/{repo}/tree/{commit}?recursive=true` | 200, 18 entries including file sizes and LFS object IDs |
| `GET /{repo}/resolve/{commit}/{file}` with `Range: bytes=1048576-1048591` | 206, exactly 16 bytes from the QAD-Q4_0 weights |

Keep `HF_TOKEN` optional. Private files require read access and [gated models](https://huggingface.co/docs/hub/models-gated) also require the account to have been granted access. Explain authorization failures in the picker and let the user return to other sources. A public listing alone does not guarantee access to the weights.

Anonymous [rate limits](https://huggingface.co/docs/hub/rate-limits) are shared by IP. Cache listings by commit, filter locally on each keystroke and space search requests at least two seconds apart. On HTTP 429 honor `Retry-After` or the `RateLimit` reset interval, show the wait and keep local navigation available. Avoid hardcoding quotas.

### 2. Pick a quantization

```text
  Download   2/3   Qwen3.5 9B MTP · unsloth

  › Q4_0             Recommended
    Q4_K_M           Unsupported
    UD-Q4_K_XL       Unsupported
    …

  ↑↓ Move    Enter Choose    Esc Back
```

Show every main variant in the selected revision, including unsupported ones. Add total size across shards and cached or partial progress from actual metadata. Group split files into one row. Start on the recommended compatible variant. Dim disabled rows and show only `Unsupported` as their status, even on focus. Block Enter on those rows and offer another source if none work.

For the first release use **one hardcoded table keyed by repository and exact variant**, shared by the picker and CLI resolver. Seed it with the local passing picks, LFM3-VL Q4_K_M and Q8_0. Record known failures from the survey. Keep the distinction between unsupported and unverified variants internal to the resolver. Promote header-only passes after a real load and generation check. A generic Q4_K_M entry would incorrectly enable Qwen3.5 and OCR. A missing shard always disables that variant. As loader support expands, replace the table's compatibility decisions with preflight results and keep the table for recommendations.

### 3. Choose extras and confirm

```text
  Download   3/3   Gemma 4 12B IT QAT · UD-Q4_K_XL

    ✓ Model weights                    Required
  › □ MTP drafter                      Optional

    Download selected files
  Space Toggle    Enter Select    Esc Back
```

- Describe each extra with a role, user-facing label, applicable model and variant, file matcher, required/optional/included state and supported formats. Render from these records so adding a new role requires no new picker screen. Resolve only files compatible with the selected weights and xellm feature set.
- Offer **Vision projector (mmproj)** for LFM3-VL and supported Qwen vision combinations, **MTP drafter** for Gemma and **DSpark drafter** for Inkling where available. List the projector as required for OCR. Show embedded NextN as **MTP included · 0 extra bytes**. Hide unrelated artifacts even if the repo contains them. When multiple compatible files exist, show the recommended format and let the user change it inline.
- Start optional downloads unchecked unless requested by a CLI flag or restored from a partial transfer. Show each file's incremental size and update the footer with total size, bytes cached, remaining transfer and free disk space. Keep the final action visible even with no extras. Enter on a checkbox toggles it. Only Enter on **Download selected files** starts preflight and transfer. For a complete cache hit, offer **Use cached files**.
- Esc returns one step with filter, selection and scroll position intact. Changing the repo or quant recomputes extras and drops incompatible choices. On confirmation replace the panel with the selection summary and transfer progress. Ctrl-C exits cleanly from any screen and preserves partial transfers.

### Transfer progress

After confirmation, reuse the picker’s space for a Windows-style transfer graph. This two-shard example uses simulated sizes and speeds.

```text
  Qwen4-35B-A3B  ·  UD-IQ4_XS                            12.07 / 18.00 GiB
  Downloading 67.1%                                   376 MiB/s  ETA 00:17

               ▗▄                  ▗▖      ▄▄
  ▟███▄▟█▖  ▄▖▟███▙    ▄▄▄█▖  ▄▄▄████▌    ▐██▙▄█▄▖
  ███████▙▄▟███████▙▟▖▐█████▙▄████████▟█▄█████████
  ███████████████████▙████████████████████████████
  └────────┴────────┬────────┴────────┬───────┴────────┬────────┴────────┘
  0%               25%               50%              75%             100%

  Shard 1  ███████████████████████████████▏░░░░░░░░░░     74.3%  191 MiB/s
  Shard 2  ████████████████████████▋░░░░░░░░░░░░░░░░░     58.8%  185 MiB/s
  Press q to pause and exit
```

Keep the terminal’s own background behind all labels, percentages and controls. Use xellm’s blue accent (`#1e64d2`) for the graph and filled bars. Use a uniform light gray (ANSI 254) behind the plot and bar tracks. Leave a blank line above the plot. Draw ticks every 12.5% along its bottom edge and label each quarter from 0% to 100%. Leave one blank line between the axis labels and the file bars. Fill each download bar strictly from left to right using `▏▎▍▌▋▊▉█` for eighth-cell precision. Reserve the vertical fill animation for context prefill. Align the file bars so they keep the same width as speeds change.

Plot aggregate throughput against bytes completed over three or four rows. Use Unicode quadrants for two horizontal samples per cell and two vertical levels per row. Leave any resumed prefix blank where speed samples are unavailable. The plot itself shows total progress, including verified cache hits and saved partial bytes. Show completed and total bytes in the header. Compute speed from newly received bytes alone. Divide remaining bytes by the smoothed aggregate rate for the ETA. Show a dash while estimating or stalled.

Give each concurrent file its own progress and speed. Show queued, paused, verifying and complete states in place of speed. For a single file, show only the graph and its header. On pause, flush each partial file and clear the entire download display, including the plot and bars. Preserve earlier terminal output. Restore the terminal and print the saved percentage and a shell-quoted resume command on separate, left-aligned lines. Include the resolved model, quant, revision and selected extras so a picker session resumes without prompting. Never include credentials or signed URLs. On completion leave a compact summary and print the resolved path to stdout.

### Implementation boundaries

Keep a small picker state machine in `src/cli/download_picker.c`. Pass display rows and selection events across the UI boundary. The CLI owns the resolver and transfer job. Reuse [terminal helpers](../../src/ui/term.c) where possible, measuring the actual output descriptor. Avoid a dependency on chat state or curses. Bound the viewport, sanitize remote text, handle resize and restore terminal mode, cursor and styling on success, cancellation and error. Provide a plain numbered fallback for interactive terminals without cursor control.

## Which quantization should xellm choose?

There is no universal Hub GGUF default. [Hub downloads](https://huggingface.co/docs/huggingface_hub/guides/download) select files or snapshots. The model API responses below listed files without designating a preferred quantization. The local llama.cpp checkout at `15dd330d`, `common/download.cpp` function `find_best_model`, tries `Q4_K_M`, `Q4_K`, then `Q8_0` and finally the first eligible file. Its token matching can select `UD-Q4_K_M`. It gives `UD-Q4_K_XL` no special priority.

Publishers also differ. LiquidAI's [LFM3 text example](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) uses Q4_K_M and its [vision example](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) uses NVFP4. Both offer a distinct Q4_0 checkpoint trained with quantization-aware distillation (QAD). [Unsloth's Qwen3.5 example](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF) uses UD-Q4_K_XL. A publisher example alone cannot establish xellm compatibility.

### Compatibility survey, 2026-12-19

Compared Hub file listings with local models at xellm `6abfdd3`. For remote candidates, fetched the first 16 MiB per shard at the listed commit, used sparse temporary files for the missing payloads and ran `gguf_open` and [xellm_plan_from_tensors](../../src/core/model_plan.c) on the tensor directories. Both Qwen4 shards were included. A pass covers the tensor plan only. It does not verify remote payloads, numerical output, tokenizer behavior or vision support. The last column gives proposed xellm picks from local files that passed planning.

| Hub repository and revision | Remote candidate | Planner result | Proposed xellm pick |
|---|---|---|---|
| [LiquidAI/LFM2-1.2B-GGUF](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF) · 5399e76c6 | Q4_K_M, standard file | Missing `output_norm.weight` | No automatic pick |
| [LiquidAI/LFM2.5-2.6B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF) · e7caca5d8 | Q4_K_M | Missing `output_norm.weight` | No automatic pick |
| [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) · cd0c74c57 | Q4_K_M | Pass | QAD-Q4_0 |
| [LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) · 1add221a5 | Q4_K_M | Pass, also ran local CPU bench | QAD-Q4_0, optional Q8_0 projector |
| [unsloth/Qwen3.5-9B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF) · 9716a636e | Q4_K_M | Q4_K token embedding rejected. Local UD-Q4_K_XL fails the same check | Q4_0 |
| [prithivMLmods/LightOnOCR-3-4B-GGUF](https://huggingface.co/prithivMLmods/LightOnOCR-3-4B-GGUF) · 8a5f9c3f8 | Q4_K_M | Q4_K in `blk.0.ssm_alpha.weight` rejected | Q8_0 with Q8_0 projector |
| [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) · 0bdc58063 | Q8_0 | Pass | IQ4_NL |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · 8078d1492 | UD-Q4_K_M | Pass | UD-Q4_K_XL, optional Q8_0 DSpark |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · 3260a77d6 | UD-Q4_K_M | Pass | UD-IQ4_XS, two shards |
| [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) · 980b060c4 | Only one main variant | Local file passed | UD-Q4_K_XL, optional root MTP file |
| [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) · 28a7093cc | No matching K or Q8 candidate | Local file passed | PTQ1_0-mtp |

Investigate the LFM2 naming difference separately before advertising an automatic choice. The two failures do not establish that all LFM2 exports fail. Keep kernel changes outside this work.

## Small C transport

The CLI uses [picohttpparser](https://github.com/h2o/picohttpparser/tree/dd573d8fa9264c646a400e96ce9f07dea6f156e4) to parse HTTP/1.1 responses and decode chunked bodies. The unmodified [C source](../../src/vendor/picohttpparser.c) and [header](../../src/vendor/picohttpparser.h) retain their MIT license notices. Only the Hub-enabled CLI links the parser. System OpenSSL handles TLS and streaming SHA-256 via EVP. [http.c](../../src/hf/http.c) owns cancellation, deadlines, redirects and validation of response lengths and ranges.

The C catalog pins revision, filename, size and digest, so direct weight URLs can be built even if the metadata API is unavailable. The Hub file servers must still be reachable for uncached weights.

- Restrict requests to HTTPS GET, port 443, certificate chain verification with system roots, hostname verification and SNI. Use bounded connect and idle waits with cancellation. Request identity encoding. Allow up to 256 fields per header or trailer block. Limit response headers to 32 KiB across informational and final responses and allow a separate 32 KiB for trailers. Bound metadata bodies and redirects. Let the decoder skip chunk extensions. Reject trailers that redefine framing or content encoding. Reject conflicting lengths, unsupported encodings, malformed chunks and unexpected bytes.
- Start at `huggingface.co`. Follow relative and absolute HTTPS redirects, including signed CDN URLs, retaining the byte range. Send `HF_TOKEN` only to the original Hub origin. Never log credentials, signed query strings or raw redirect headers. Reject downgrade redirects and URLs containing user information.
- Reuse [json.h](../../src/vendor/json.h). Keep transport, Hub resolution and local storage in separate files under `src/hf/` with a small caller-owned configuration. Return ordinary file paths to the CLI. Keep networking out of the engine, GPU, UI and model loaders. Use llama.cpp as a behavioral reference.

## Resolution before transfer

1. Resolve the requested revision once via the [Hub API](https://huggingface.co/docs/hub/api). Record the full commit. Use the revision endpoint with `blobs=true` for the complete list of siblings and their LFS records in a single response. Record each exact path, byte length and LFS SHA-256. Use the LFS object identity, never the Git pointer blob ID or Xet storage hash. Initially require an authoritative SHA-256 for weights. Pin a separate draft repo independently.
2. Prefer exact file, then explicit case-insensitive quantization, then a small repo-specific table based on the survey. For unlisted repos try Q4_K_M, Q4_K, Q8_0 and UD-Q4_K_M, subject to preflight. Reject ambiguous or missing choices. Never silently substitute a different requested quant or choose the first file. Distinguish QAD-Q4_0 from plain Q4_0 and UD from standard variants.
3. Group split files by directory, stem and shard count. Require exactly shards 1 through N. For Qwen4 UD-IQ4_XS, prefer the pinned set at `3260a77d6`. Reuse a complete cached set at `85a51187d` when the pin is incomplete and no revision was requested. The first shard changed digest without changing size. Resolve either shard filename to the complete set. Preserve subdirectories. Exclude projector, drafter, imatrix and legacy files from primary candidates. Handle dot-separated OCR names, Gemma's root `mtp-*.gguf`, Inkling's current `dspark-*.gguf` and Bonsai's **main** `-mtp.gguf`. Embedded NextN needs no separate download. Fetch auxiliaries only when required or requested and pass explicit paths to the existing loaders.
4. Before committing to a large transfer, fetch a growing prefix of each missing shard into its actual partial file. Start at 16 MiB and retry truncated metadata at 32 MiB. [gguf.c](../../src/core/gguf.c) bounds allocations and checks offsets against the declared full sizes. Plan from the combined tensor descriptors without dereferencing missing weights. Reuse the downloaded bytes. Keep full-file validation on normal open. Report the first rejected tensor before fetching payloads.

## Concurrent files

The local llama.cpp checkout at `15dd330d` deduplicates tasks by local path in `common/arg.cpp` and launches one asynchronous transfer per unique file in `common_download_run_tasks` in `common/download.cpp`. The range request resumes a single file at its saved offset.

Start xellm with **two concurrent files** per job. Deduplicate by content digest and queue remaining shards or extras. Each worker owns one sequential stream, lock, partial and retry state. A single renderer reads progress snapshots and handles input. When pausing or cancelling, signal all workers and save each offset independently. Keep completed files if another transfer fails. Verify every requested file before publishing the complete selection. Compare one and two workers on the same cold download before tuning the limit.

## Resume and publication

Use the [Hub cache layout](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) under `HF_HUB_CACHE`, then `HF_HOME/hub`, then the XDG or home default. Reuse completed blobs and snapshots. Keep xellm partials separate from other clients' incomplete files. Never modify the inference KV cache.

- Save a small atomic manifest keyed by repository, requested revision, quant and auxiliary choices before downloading. Include the immutable commit, paths, lengths and digests. An interrupted job resumes that manifest even if `main` moves. An explicit different revision starts a separate job. Never persist expiring URLs.
- Lock by digest with a Hub-compatible advisory lock during transfer. Recheck completed files after locking. Use a private partial beside the blob on the same filesystem. Determine the offset from its actual length with 64-bit file I/O. Reject oversized partials. Rehash the saved prefix before continuing a transfer with bounded memory and stream new bytes through the same digest context. This trades sequential disk reads for zero repeated network bytes. Keep the digest state across retries in one process.
- Request `/owner/repo/resolve/<commit>/<encoded-path>` with `Range: bytes=N-M` for offset N through the final requested byte M. Check headers **before writing**. For a nonzero offset require 206 and a [Content-Range](https://www.rfc-editor.org/rfc/rfc9110.html#section-14.4) starting at N with matching total and valid end. Enforce the response byte count. Only accept 200 for a fresh full transfer. On ignored ranges preserve the partial and explain the failure. Check a complete partial locally before making a range request. Stop on HTTP 416 and retain the partial.
- On disconnect retry from the last successfully written byte. Re-resolve expired CDN links from the pinned Hub URL. Bound retries with backoff and honor Retry-After for 429 and temporary server errors. Stop on Hub authorization errors, disk full or cancellation. Preserve progress on interruption, flush on orderly exit and expose stale or corrupt partials separately. A digest mismatch must never publish a file.
- Check size and SHA-256 before publication. Recheck competing writers, sync the file and atomically publish while still holding the per-blob lock. Create relative snapshot links under `models--owner--repo/snapshots/<commit>/`. Keep existing Hub branch refs untouched. xellm resolves its pinned snapshots directly by commit. Validate paths and prevent traversal or symlink escapes on writes. Return the first shard only when every required file is ready.

A live probe against LFM3-VL QAD-Q4_0 followed a 302 and returned 206 with `Content-Range: bytes 1048576-1048591/1049615648`. This establishes byte-range support on that route. Exercise failure paths independently.

## Delivery order and acceptance

1. **One pinned file.** Build transport, persistent partials and verified publication. With a local fixture, interrupt at arbitrary offsets, kill the process, expire a redirect and drop connections. Count body bytes to prove no saved prefix was transferred again. Test over 4 GiB, short writes, 200 on resume, wrong ranges, 416, corrupt bytes, concurrent writers and low disk space. Verify no cross-origin token forwarding and reject untrusted certificates.
2. **Model resolution.** Add the dry run, survey cases, preflight, shards, auxiliary pairing and offline reuse. Test a moving branch and interrupted second shard. Ensure a second offline invocation makes zero network requests. Keep normal CI independent of Hub availability.
3. **Inline picker.** Exercise the three steps with fixture listings and a pseudo-terminal. Check disabled rows, filtering, back navigation, required extras, changed sources, partial job recovery, narrow terminals, cancellation and redirected stdout. Assert no weights are requested before confirmation.
4. **CLI integration.** Wire local and remote inputs into the same model-opening path. Update README and architecture docs only once usable. Run `make check`, CPU-only and HF-enabled builds, then a serialized real-model smoke run with stop/resume and a matching local baseline. Record network bytes, wall time, peak memory and prefix rehash cost before considering parallel ranges.

Defer uploads, Git operations, Xet reconstruction, detached background downloads, arbitrary endpoints and full Hub cache management. One sequential stream per file is the baseline.
