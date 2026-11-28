# Bonsai FFN gate/up/down and preparation/GEMM profile

2026-11-28; profiler revision `a542772`, branch `perf/bonsai-mtp-projection`.
CPU-only Core Ultra 7 255H, 10 workers, AC/performance profile. All model runs
strictly sequential under `/tmp/lfmolith-perf.lock`; no concurrent benchmarks.

Same technical-monograph TG512 request as the preceding phase profile:
105 prompt tokens, 512 generated tokens, context 2048, think enabled,
temperature 0, top_k 1, repeat penalty 1, ignore_eos, MTP K=3, p_min=0.5.
Counters reset after prefill. No inference kernel, precision, RNG, draft policy
or vocabulary change. This experiment only adds opt-in timers.

## Validation and overhead

| Run order | Decode tok/s |
|---|---:|
|Unprofiled control 1|24.89|
|Detailed profile|24.87|
|Unprofiled control 2|24.88|

Complete reasoning and answer text match across all three runs. Acceptance is
352/402 (87.6%) in each. Compared with mean control throughput, profiled time
per token is ~0.06% higher, too small to resolve from this single bracket.
Do not treat this as a precise overhead estimate or optimization speedup.

`make check` passed before measurement, including FFN-role classification,
grouped gate/up counts, logical-byte accounting, disabled/reset behavior and
bitwise output preservation. Engine suite: 1813 checks. All GPU/server/Python
regressions passed. Raw traces, responses and server diagnostics are retained;
summary.json records complete-response equality and hash.

## Exclusive FFN split

Profiled decode wall: **20591.119 ms**. The rows below are mutually exclusive,
but nested within the target verification/fallback phases in the parent report.

| Component | Total ms | Whole decode |
|---|---:|---:|
|Gate/up pooled GEMM|6659.548|32.34%|
|Down pooled GEMM|3131.554|15.21%|
|Gate/up preparation|72.249|0.35%|
|Down preparation|213.498|1.04%|
|**All instrumented target FFN**|**10076.849**|**48.94%**|

Preparation includes the copy/sign/permutation/Hadamard/Q8 path and its dispatch
inside ops_mm. It excludes initial RMSNorm and SiLU multiplication, which retain
the existing separate operator timings. Pooled GEMM includes scheduling, waits,
weight access, unpacking and arithmetic; this is not isolated XMX or CPU arithmetic
time. Only CPU Bonsai target FFN calls with exact batch size 1..16 are classified.
Plain NextN FFNs and GPU paths are outside these new counters.

![FFN split](ffn_split.png)

## Shapes and dominant batch

Gate/up are two `[5120 -> 17408]` matrices sharing preparation, grouped as
`in=5120, out=34816`. Down is `[17408 -> 5120]`. All 64 target layers have
these FFN dimensions. Each role had the following grouped-call counts:

| Batch n | Calls per role |
|---:|---:|
|1|448|
|2|1280|
|3|1088|
|4|7424|

### Four-token verification

| Role | Prep ms | Pooled GEMM ms | Logical weight GB | Effective logical GB/s |
|---|---:|---:|---:|---:|
|Gate/up|55.958|5127.209|351.525|68.56|
|Down|169.243|2392.282|175.762|73.47|

Four-token gate/up GEMM is **24.90% of the complete decode window**, and
four-token down GEMM is **11.62%**. The 25.17%/12.44% values obtained when
including preparation should not be confused with GEMM-only shares.

The byte counter is the minimum logical repacked weight footprint per grouped
call, including padded rows and scales. Effective GB/s is that byte count divided
by pooled wall time, not hardware-measured DRAM traffic. Cache reuse, repeated
reads, activations, outputs and worker synchronization prevent reading these
values as a physical memory-controller utilization measurement.

Detailed per-batch values and matrix counts: ffn_detail.csv.

## Decision and next experiment

**Target the four-token grouped gate/up GEMM first.** Preparation accounts for
only 1.39% of decode. Even eliminating all measured FFN preparation would improve
throughput by at most ~1.4% under otherwise fixed costs. More transform fusion
cannot produce a substantial gain on this workload.

Use the actual grouped task (two matrices, output rows 17408 each, width 5120,
Q8-32, n=4) in the next synthetic experiment. The earlier generic streaming test
used 5120 output rows; preserve the application's grouping and row scheduler.
Measure one scheduling/prefetch change at a time, with 6/8/10/12-worker controls,
logical-byte throughput, and exact output checks. Reject configurations that
only improve cached tiles or materially hurt n=1..3. The failed 8x4 and K-tiled
candidates remain rejected; do not silently reintroduce them.

Before another kernel rewrite, distinguish worker scheduling/memory latency from
instruction throughput with available CPU sampling counters or a controlled
same-shape microbenchmark. No perf-counter samples were collected here. Compact
packing is still a separate hypothesis, with extra unpacking cost to measure.

Reducing just four-token gate/up GEMM wall time by 20% would save ~1.025s and
imply ~5.24% total throughput gain if every other cost stayed fixed. This is a
budget for evaluating a candidate, not a promised improvement.

## Reproduction

Use tools/bench_bonsai_e2e.py with the same options as ../phase_profile/RESULTS.md
and output directories control1/profiled/control2. Enable
`--lfmolith-arg=--profile` only in the middle run. Preserve the sequential lock.
The `ffn detail:` records contain role, exact batch, grouped dimensions, calls,
matrices, prep_ms, gemm_ms and weight_bytes. Timing and accounting are disabled
by default. Separate samples by batch instead of averaging unrelated shapes.
