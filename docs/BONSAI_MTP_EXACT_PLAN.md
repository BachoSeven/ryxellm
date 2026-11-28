# Accuracy-preserving Bonsai MTP optimization

Date: 2026-11-28. Feature branch: `perf/bonsai-mtp-exact`.
Starting point: `771db31`, branched from `perf/bonsai-bet1`.
Status: implementation plan; no new optimization results claimed.

Follow-up: [profile-guided next experiments](BONSAI_MTP_NEXT_PLAN.md) updates
the priority order using the completed phase/FFN profiles and rejected kernel
experiments. The constraints below remain applicable.

## Objective and constraints

Improve CPU Bonsai speculative decode and its small-batch verification path on
Core Ultra 7 255H / Arc 140T. Preserve current model weights, Q8-32 activation
quantization, FP32 GDN state, full vocabulary, sampler, and speculative acceptance
rules. Optimize the existing K=3 path first; keep K=1/2/4 working.

The accuracy contract is stronger than matching a few completions: optimized
operators must reproduce the existing path bit-for-bit on the same CPU backend,
including quantized bytes, logits, recurrent state, and rollback state. Preserve
floating-point accumulation order, FMA placement, rounding, and Hadamard stages.
An experiment that cannot meet this contract is deferred, not enabled with a
looser tolerance. Existing baseline approximation relative to FP32 is unchanged.

Do not add Q8-128 activations, BF16/FP16 state or alpha/beta weights, approximate
vocabulary shortlists, approximate nonlinearities, or new INT8 GPU verification
in this branch. Do not retry external-pointer import without new driver evidence.

Microbenchmarks are the primary performance gate. No full-model throughput
sweeps during development. A small final model qualification is a separate,
explicitly approved step; if omitted, report only kernel wins and leave
end-to-end speed and model-level equivalence unqualified.

## 1. Establish controls and correctness coverage

Already implemented: Copy-on-Verify GDN with replay, pending NextN catch-up merged
with first draft, NextN transform override, guided GDN scheduling, row-tiled GDN,
and specialized three-token PTQ GEMM. Audit and test these; do not count them as
new improvements.

Use the starting revision as the immutable control and retain a separate control
build. The historical 19.71 tok/s and later balanced-profile ~10 tok/s are not
comparable evidence of a win or regression. Record power profile, AC state,
frequency/temperature, affinity, compiler flags, driver, commit, model metadata,
and allocation mode with every run. Do not change the user's power profile.
Pause performance measurements when AC or a stable idle environment is absent.

Before optimization, add a tiny synthetic Qwen35/GDN + NextN fixture with
multiple key/value groups and transformed trunk/head but ordinary NextN weights.
Keep the original operators selectable internally by the test/benchmark harness.
Test each accepted prefix length 0..K+1, including all-accept and first-token
rejection, followed by another forward and another draft. Compare logits, GDN,
conv buffers, KV positions, pending tokens/hidden states, and emitted tokens.
Cover chunk splits, reset, checkpoint/save/restore, context exhaustion, aborts,
allocation failure, and alternating sessions sharing an engine. Correct any
baseline state-management defect in a separate commit before performance work.

## 2. Implement candidates in this order

### A. Batched alpha/beta projection and normalized-input reuse

In `src/ops.c`, specialize alpha/beta projection for n=2,3,4. Load each FP32
alpha/beta vector once, update independent accumulators for all tokens, and retain
the existing per-token lane reductions and nonlinearities. Keep generic fallback
for other batch sizes and scalar builds. Do not change storage precision.

Reuse the already computed, unrotated normalized input only when its lifetime and
normalization operation exactly match the existing preparation. Pass that input
explicitly to the internal helper; do not infer validity from scratch contents.
Keep the original normalization fallback for callers without that guarantee.
Measure batching and normalization reuse as separate experiments.

### B. Compact PTQ repack retaining Q8-32

Add an explicit internal repack-layout tag and layout-specific size/stride
helpers in `src/model.h` / quantization code. Preserve GGUF type143 and on-disk
format. Never overload the existing 2-bit layout silently.

Build the five-trit representation from exactly decoded integer trits, retain
FP16 scales, and pad row tails deterministically. Implement dot16 and verify
GEMM n=2,3,4, with generic fallback. Unpack into the same logical Q8-32 groups;
preserve each group's sigma correction, floating conversion, scale application,
and accumulation order. Do not combine four Q8 scales into one.

Validate every codeword, all row tails, zero/negative scales, nonuniform scales,
and random activation ranges against the existing repack kernels. Exhaustively
check small integer blocks and use bitwise output comparisons for full shapes.
Inspect generated assembly for spills, excessive divisions, and unpack overhead.

Initially make compact packing an opt-in CPU-only model-load mode with symmetric
`--ptq-compact` / `--no-ptq-compact` flags, default off. Requested compact mode
requires `--no-gpu`; reject incompatible GPU configuration with a clear error.
Keep the existing layout for auto/GPU operation. Do not duplicate several GB of
weights to make this experiment transparently hybrid. Register both flags in
shared CLI parsing and subcommand help; keep the existing public engine APIs.

### C. Fuse CPU Hadamard preparation without changing arithmetic

Add an AVX2 Hadamard-128 plus Q8-32 preparation path. Preserve the current
butterfly order, normalization multiplication, per-32-element quantizer and tie
handling. Fuse source copy/sign application first; keep an unfused oracle.
Then add a grouped-GDN source iterator that avoids materializing the permutation.

Measure input widths 5120, 6144, 17408 at n=1..4. Keep raw normalized hidden
states available for alpha/beta and NextN. Only attempt producer fusion after
standalone equivalence passes, and preserve intermediate rounding boundaries.

### D. Remove measured scheduling and head overhead

Benchmark pool dispatch and guided-queue costs independently of arithmetic.
Sweep per-operation thread counts 6/8/10/12 and work grains for projection,
verification GEMM, GDN, and head. Introduce operation-specific static choices
only if wins exceed noise; retain generic fallback. Do not change CPU affinity
or global thread defaults based on one kernel.

Measure full-vocabulary draft-head projection and confidence calculation as one
stage. Consider accumulating per-worker exact argmax while writing logits,
retaining first-index tie semantics and the current probability summation order.
Keep every vocabulary row and the existing confidence threshold. Reject this
candidate if parallel reduction changes confidence/draft decisions.

### E. Tune draft length only after fixed-policy wins

Keep K=3 and current p_min fixed through A-D so acceptance changes cannot disguise
kernel regressions. Record acceptance by position and emitted tokens per cycle
from existing traces. Use measured draft/verify/replay costs to rank K=1..4:

`expected emitted tokens / (draft time + verify time + expected replay time)`.

Do not infer cycle yield from aggregate acceptance alone. Automatic adaptive K
is deferred until target-distribution preservation, RNG consumption, cancellation,
and pending-state behavior are proven. Report a fixed-K recommendation only
when later model qualification supplies the necessary acceptance evidence.

## 3. Microbenchmark protocol

Add `bench/bench_bonsai_mtp` with dedicated help, deterministic seeds, correctness
checks before timing, CSV output, and selectors for prep, PTQ GEMM, Hadamard,
GDN verify/replay, draft head, and scheduling. It must not load the full model.
Use synthetic data at real operator dimensions and recorded allocation metadata.

- Shapes: widths 5120/6144/17408, relevant output dimensions including vocab
  248320, n=1/2/3/4/5/8. Include n=5 for K=4 verification.
- Memory: both cache-resident tiles and a rotating synthetic weight working set
  at least 4x detected LLC; cap benchmark allocations at 512 MiB. Touch pages
  before timing and report actual working-set size, alignment, and hugepage use.
- GDN: S=128, Hk=16, Hv=48, 48 synthetic layers; measure ordinary forward,
  copy-on-verify, commit, and each replay prefix separately. Include ownership
  handoff between sessions. Do not benchmark only the pointer swap.
- Timing: serialize jobs, warm up, run control-candidate-control with at least
  six samples per arm, report median and spread, and repeat the sequence twice.
  Record wall time, cycles if available, effective bytes/s, and allocation bytes.
  GPU jobs and CPU streaming tests must not overlap.
- Promotion: pass exactness first; require >=5% target-stage improvement against
  both neighboring controls in both sequences, with no >3% regression in other
  supported batch sizes or in the synthetic complete-stage benchmark. If noise
  overlaps the result, collect more samples or retain the control.
- Keep one change per experiment. Log failures and rejected approaches as well
  as wins. Combined candidates must be remeasured; do not multiply isolated gains.

Store timestamped CSVs, configs, and a JSONL ledger under
`docs/bench/bonsai_mtp_exact/`. Each record identifies base/candidate commit,
shape, layout, activation/state precision, threads, power state, memory footprint,
correctness result, timing distribution, and keep/reject decision. Use assembly
inspection and available perf counters to distinguish unpack, bandwidth, TLB,
and synchronization limits; missing counters do not invalidate wall-time tests.

## 4. Qualification, ceilings, and delivery

Run `make check` after each implementation milestone and focused sanitizer tests
for layout bounds and session lifecycle changes. Never loosen tolerances or
alter original test RNG sequences to accommodate an optimization.

For an approved bounded model qualification, compare base and candidate on the
same fixed prompt/token fixtures, K=1/2/3, and fixed seeds. Require identical
greedy tokens and draft/accept traces for fixed-policy candidates; test stochastic
sampling separately against unchanged acceptance/RNG behavior. Include rejection,
all-accept, multi-turn rollback, and a long-context correctness case. Do not call
short greedy matches proof of distributional equivalence. Run a small serialized
control-candidate-control timing set only at that final qualification stage.

The conditional short-context memory ceilings at 102 GB/s are ~39.3 tok/s for
current packing and ~46.5 tok/s compact at 3.44 emitted tokens/cycle. They exclude
compute, replay and dispatch overhead and are not acceptance criteria. Preserve
FP32 state: compact weights reduce the estimated base pass from 7.196 to
5.996 GB, without the extra numerical tradeoff of BF16 state. Recompute ceilings
from measured streaming bandwidth and actual cycle yields before publishing.

Commit each validated candidate separately on this branch. Update README and
benchmark documentation with measured results, exactness evidence, rejected
experiments, and remaining limits. Keep compact packing opt-in until model
qualification passes. Do not merge to main on microbenchmark evidence alone;
require comparable pp/tg measurements per AGENTS.md at merge time. If full-model
runs remain deferred, finish with a tested feature branch and clearly label
end-to-end performance as unverified.
