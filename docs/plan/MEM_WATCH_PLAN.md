# MEM_WATCH_PLAN.md — Swap/Eviction Detection and Re-warmup

Status: **plan only, not implemented.** Drafted 2026-12 after the Qwen4-35B-A3B
swap incident (RESEARCH.md, 2026-12-20).

## Goal

Detect when model weights are no longer resident in RAM (evicted from page cache
or anonymous heap swapped out), show a dim notice in the chat, re-warm the
weights before actual pp/tg resumes, and keep going.

## Background: how weights live in xellm

- GGUF shards are mapped **file-backed, read-only**:
  `mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0)` (`src/core/gguf.c`,
  `mmap_shard`). Tensor `data` pointers point directly into the mapping
  (`gguf.h`).
- Repacked slabs live in anonymous memory allocated in `src/core/model.c`.
- Qwen4 keeps MoE experts in the mmap (~17.45 GB per
  `docs/plan/QWEN4_TG_THERMAL_PERF_PLAN.md`) — the biggest eviction risk case.

### Key nuance: file-backed eviction ≠ "swap" as the kernel counts it

For file-backed mappings, pages "going to swap" really means **page-cache
eviction**. Refaults of file pages are **minor** faults:

- `maj_flt` in `/proc/self/stat` does **not** see them.
- `VmSwap` in `/proc/self/status` does **not** see them.

Those two only catch the *other* failure mode — xellm's own **anonymous heap**
being swapped, exactly the 2026-12-20 incident (`VmSwap=273 MiB`,
`RssAnon=6.6 MiB`, 44.5 GB SSD reads, <10 tok/s). Detection therefore needs
residency checks, with fault counters as a cheap complement for the heap case.

Since the mapping is `MAP_PRIVATE PROT_READ`, eviction is **purely a
performance issue** — pages refault transparently, correctness is never at
risk. This feature is heuristic UX; user-facing wording should be
"weights no longer fully resident" rather than "swapped".

## Detection (combine all four, all cheap)

1. **`mincore()` sampling** — the direct residency check.
   - Sample N pages (128–512, stride or random offsets) across each shard
     mapping every ~32–64 generated tokens.
   - A full bitmap for a 20 GB mapping is 5 MB, but sampling catches thrash
     within a few tokens; cost is microseconds.
   - THP note: `mincore` granularity is base pages; 2 MiB huge-page
     residency is reflected correctly.
2. **Per-token latency watchdog** — the user-visible symptom.
   - Keep an EWMA/median of token time (timing already exists in
     `engine_profile.c`). If k consecutive tokens exceed ~5–10× the median,
     run an immediate `mincore()` check to confirm *why* it is slow.
   - Works regardless of mechanism (page eviction, anon swap, thermal).
3. **PSI memory pressure** (`/proc/pressure/memory`, `some avg10`) — optional
   early warning: when pressure rises, sample more aggressively *before*
   tok/s collapses.
4. **`maj_flt` delta** from `/proc/self/stat` — cheap, specifically catches
   the anonymous-heap-swap case from the Dec 20 incident.

## Re-warmup

- **Gate on `MemAvailable` first.** Lesson from 2026-12-20: blind shard-wide
  `MADV_WILLNEED` under low headroom made things worse (it evicted the heap).
- Then `MADV_WILLNEED` on hot ranges (reuse the existing
  `advise_gguf_range()` helper, `src/core/model.c`) plus a quick stride-touch
  pass. A background thread doing 64-byte-stride reads beats serial `read()`
  because it triggers kernel readahead; the mmap'd MoE experts already keep
  default `MADV_NORMAL` (~544 KiB sequential readahead per expert).
- Two possible resume policies:
  - **Block briefly**: notice → re-warm → resume pp/tg (simplest, best if
    eviction is caught early by the periodic sampler).
  - **Warm async**: notice → resume immediately, first few tokens trickle at
    disk speed while warming completes in the background (better if caught by
    the latency watchdog mid-generation).

## Chat wiring

- Plumbing exists: `chat_emit_notice()` (`src/ui/chat_int.h`, used for
  `[interrupted]` etc. in `src/ui/chat.c`) and the gen event callback
  (`chat_ui_gen_ev_cb` in `src/ui/chat_worker.c`).
- Generation runs in the worker thread, so the notice should be emitted as an
  event from there, e.g. dim text: `"[weights evicted from RAM — re-warming…]"`.

## Proposed shape

New small module `src/core/mem_watch.c` (+ `mem_watch.h`):

```c
/* Ranges registered from gguf.c shard mappings and model.c slab bounds. */
typedef struct { const void *base; size_t len; int is_anon; } memw_range;

memw_state  memw_init(const memw_range *ranges, int n);
memw_result memw_sample(memw_state *s);   /* OK | DEGRADED | EVICTED */
                                       /* mincore sample + maj_flt + optional PSI */
void        memw_rewarm(memw_state *s); /* MemAvailable-gated WILLNEED + threaded touch */
void        memw_free(memw_state *s);
```

Hooks:

- **Periodic**: tg loop calls `memw_sample()` every K tokens (cheap
  background check).
- **On-spike**: latency watchdog triggers `memw_sample()` immediately; on
  `EVICTED`, emit the chat notice and call `memw_rewarm()`.
- UI layer only reacts to events; no new dependencies downward.

## Open questions

- Where exactly to place the periodic sample in the tg loop (engine core vs.
  `gen_stream`/runner level) — needs a look at where per-token callbacks fire.
- Whether `serve` should get an equivalent signal (log line) or skip it for now.
- Tuning: k (spike threshold), sample count, sample interval — start with
  k=4, 256 sampled pages, every 64 tokens and measure on Qwen4-35B-A3B.
- Interaction with thermal throttling: the latency watchdog fires on both;
  `mincore` disambiguates, but the notice wording differs per cause.
