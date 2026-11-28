# Bonsai MTP decode phase profile

2026-11-28, profiler revision7ad7e22. Core Ultra7 255H, CPU-only,
10workers, AC/performance profile throughout. Strictly sequential
unprofiled → profiled → unprofiled, guarded by the benchmark lock.
No inference optimization or precision change in this experiment.

Same TG512 server workload as the preceding end-to-end comparison:
105prompt tokens,512generated tokens, context2048, thinking on,
temperature0/top_k1/repeat_penalty1/ignore_eos, K3, p_min0.5.
The standard technical-monograph prompt comes from tools/bench_compare.py.
Server profile counters reset after prefill and disable after decode.
The decode window includes sampling, token emission and response preparation.

## Overhead and correctness

| Run | Decode tok/s |
|---|---:|
|Unprofiled control1|24.91|
|Profiled|24.77|
|Unprofiled control2|25.10|

Profiled time per token is0.95% higher than inferred from the mean control
throughput. This single bracket is an overhead estimate, not a precise
statistical attribution. All three captured reasoning AND answer strings are
identical. Acceptance is352/402(87.6%) in all three runs. JSON response hashes
and metrics are retained in summary.json; response text and traces are in the
run directories. Profiling does not change model weights, quantization,
acceptance policy or RNG calls.

`make check` passed, including profiler boundary/reset/disabled-state tests,
GPU/server regressions and three Python tests, before these measurements.

## Exclusive top-level time

Decode wall:20668.066ms. Total160draft attempts,153verification cycles,
7fallback cycles,120all-accepted cycles and33partial/rejection cycles.
Mean yield is **512/160=3.20 emitted tokens per draft attempt**, not3.44
inferred from an aggregate acceptance ratio.

| Phase | Total ms | Decode share | ms/emitted token |
|---|---:|---:|---:|
|Target verification|17074.537|82.61%|33.349|
|Drafting (including catch-up/head/selection)|2859.681|13.84%|5.585|
|Ordinary-forward fallback|562.156|2.72%|1.098|
|Rollback (including replay)|135.420|0.66%|0.264|
|Token emission/stream writes|20.899|0.10%|0.041|
|Target sampling|14.061|0.07%|0.027|
|Accept bookkeeping|0.888|0.004%|0.002|
|Unaccounted remainder|0.424|0.002%|0.001|

API-boundary timers include early-return paths. Top-level timers do not overlap;
sampling/emission are measured in the caller. Sum reconciles to wall time within
rounding. Remainder includes caller bookkeeping and timer overhead. The nested
rows below are subsets and MUST NOT be added again to top-level totals.

![Phase wall times](phases.png)

## Nested details and cycle classes

- NextN trunk/setup/hidden-state handling:1204.309ms (~5.83% of decode).
- NextN full-vocabulary head:1610.154ms (~7.79%).
- Draft argmax/confidence selection:44.795ms (~0.22%).
- Target verification output head:741.78ms (~3.59%).
- GDN replay:118.993ms,33calls,68replayed token positions (~0.58%).
- GDN pointer commit:0.008ms, negligible at this resolution.
- NextN executed batch sizes: n1:302,n2:17,n3:21,n4:105. These include
  catch-up; they are not per-position acceptance counts.
- Verify batches: n2:20,n3:17,n4:116. There were555verified token positions.
- Accepted-prefix histogram:0:9,1:30,2:20,3:94 (153verification cycles).
- Complete all-accepted cycles:15699.813ms/120=130.83ms each.
- Partial/rejection cycles:4359.729ms/33=132.11ms each.
- Fallback cycles:608.410ms/7=86.92ms each, including attempted drafting.

Per-position draft timings are not yet separately instrumented. NextN timing
aggregates all calls, including deferred catch-up where it executes. The legacy
assistant=0 fields in the raw profile belong to the Gemma counters; use the
new NextN fields for Bonsai. Stop-at-limit cycles are classified by their actual
accepted prefix; this is not a long-context or stochastic-distribution test.

## Where verification time goes

The existing operator profiler now describes decode only. Its `pp` label means
multi-token VERIFICATION, not prompt prefill, because counters reset after
prefill. Values below multiply the printed per-call means by the respective
153multi-token and7single-token calls, so they have print-rounding error:

| Operator group | Approx total ms | Whole-decode share |
|---|---:|---:|
|FFN projections|10098|48.9%|
|GDN input/output projections|3409|16.5%|
|GDN prep/conv/recurrence|1418|6.9%|
|Attention projections|1048|5.1%|

`mm_ffn`, `mm_conv` and `mm_attn` include preparation/transform and worker-pool
costs inside those measured sections. They are not pure hardware GEMM timings.
NextN operator details are not included in these target-forward groups. No
hardware sampling/perf-counter evidence was collected in this pass.

## Decision

Focus on **target FFN projections**, followed by GDN projections. Do not spend
another iteration on rollback or confidence scanning. Eliminating rollback
entirely would save less than0.7% of this workload.

Next measurement: split FFN time into gate/up versus down, and within those
separate transform/quantization preparation from pooled GEMM. Collect per-shape
calls, batch size and actual matrix dimensions, then choose a kernel/layout
experiment from the dominant shape. Sampling the same region with perf is useful
if permissions permit, but it is not required to get this timing split.

Reducing FFN wall time by20% would remove ~2.02s and imply ~10.8% overall
throughput improvement, assuming other costs stay fixed. This is a conditional
budget, not a promised optimization result. The failed8x4 and K-tiling experiments
show why that budget needs a measured candidate rather than another register-count
argument.

## Reproduction

Use the same `tools/bench_bonsai_e2e.py` command documented in ../e2e/RESULTS.md
with the current binary, and distinct output directories control1/profiled/control2.
For the middle run only, add `--lfmolith-arg=--profile`. Keep the lock and other
settings identical. All runs must complete and servers stop before the next.
Raw server diagnostics are copied to server.txt in each run directory.
