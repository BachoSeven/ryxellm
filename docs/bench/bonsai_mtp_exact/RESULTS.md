# Exact batched alpha/beta projection milestone

Control: f19d205. Core Ultra 7 255H, AC, performance profile. No power
settings changed. Single-thread synthetic projection, E=5120, 48 heads,
n=1..4. Streaming mode rotates through 48 layers (~94 MB); cached mode
uses one layer. Each arm has six samples after warmup, 32 repetitions.
Two sequential control/candidate/control sequences; no full-model runs.

The candidate loads alpha/beta weights once per token batch, maintaining
independent two-lane FMA chains, the same reductions and nonlinearities.
Alpha and beta use separate passes to bound register pressure. Every
synthetic head is checked bitwise before timing. Generic shapes and n=1
use the original projection.

| Streaming n | First control/candidate/control ns/head | Repeat candidate/control ns/head |
|---:|---|---|
| 2 | 1662.7 / 1411.8 / 1651.7 | 1428.0 / 1696.6 |
| 3 | 2074.0 / 1653.7 / 2043.2 | 1700.6 / 2084.3 |
| 4 | 2478.4 / 1986.5 / 2464.6 | 2063.3 / 2519.1 |

Candidate improves the streaming stage by approximately 15–20%, with
bitwise parity. This is not an end-to-end MTP throughput claim. No
precision, vocabulary, sampling or acceptance changes were made.

`make bench/bench_bonsai_mtp && ./bench/bench_bonsai_mtp` reproduces the
synthetic experiment. Raw CSVs include all arms and batch sizes.

Remaining plan work: tiny GDN/NextN lifecycle fixture, normalized-input
reuse, compact packing, fused Hadamard preparation, scheduling/head
experiments, and later model qualification. Helper-agent work on compact
packing and the fixture was interrupted by a usage limit; incomplete
changes were excluded from this milestone.

Current delivery branch: `perf/bonsai-mtp-projection`. Regression suite: `make check`.

## Normalized-input reuse

The Bonsai CPU forward path already retains unrotated RMS-normalized inputs
in `fa`; its matrix preparation transforms a separate copy. Pass those inputs
and their explicit row stride to the alpha/beta helper, retaining the original
normalization fallback for other paths. No buffer-validity inference or global
state flag is used. Synthetic integration tests compare both paths bitwise
for n=1..8 with padded strides and two worker threads.

`./bench/bench_bonsai_mtp --norm-reuse` measures complete alpha/beta preparation,
including worker-pool overhead, at E=5120/Hv=48. The already required initial
normalization is outside both timed paths. Weights (~2 MB) are cache resident.
AC/performance profile unchanged; two sequential control/candidate/control
sequences, six samples per arm, 128 calls/sample. All outputs checked before
timing; no concurrent benchmarks and no full-model runs.

| Threads | n | Control / candidate / control median ns, sequence 1 | Sequence 2 |
|---:|---:|---|---|
| 10 | 1 | 7970 / 4524 / 7885 | 7836 / 4742 / 8010 |
| 10 | 2 | 13211 / 6447 / 13264 | 13036 / 6275 / 12936 |
| 10 | 3 | 17734 / 8318 / 17796 | 17984 / 8439 / 17774 |
| 10 | 4 | 17035 / 10339 / 17230 | 17237 / 10460 / 17256 |

Ten-thread preparation improves ~39–53%; one-thread gains are only ~2–3%,
inside the plan's 5% promotion threshold. CPU Bonsai reuse removes deterministic
redundant work without changing arithmetic, but no significant single-thread
speedup or end-to-end gain is claimed. Raw samples: `norm_reuse.csv`.

## End-to-end qualification

[Sequential TG512 comparison](e2e/RESULTS.md): baseline median 24.65 tok/s,
optimized 24.38 tok/s (-1.1%). No end-to-end win measured; complete captured
reasoning/content matched for the final pair.

## Next candidate after measurement

[Verification bandwidth diagnostic](verify_roofline/RESULTS.md) recommends
measuring an8row x4token PTQ kernel before compact repacking. Two serial
synthetic runs put n4 at72–81GB/s effective weight bandwidth versus113–118GB/s
for read-only scans, with vector stack traffic in the current four-token path.
No candidate implementation or end-to-end gain is claimed.

## Eight-row four-token candidate verdict

[Implemented and rejected](8x4_candidate/RESULTS.md): bitwise parity passes,
but two isolated microbenchmark sequences show no repeatable 10-thread win.
Cached single-thread gains (~8–9%) are outweighed by streaming regressions.
Production code is unchanged; the experiment patch and measurements are retained.
No additional full-model benchmark was run after the failed kernel gate.

## K-tiled two-token verification verdict

[Implemented and rejected](k_tiled_candidate/RESULTS.md): exact accumulator
carry across K tiles passes bitwise tests, but512–4096-input tiles all lose
~6–12% streaming throughput. Repeated unpacking outweighs the hoped-for cache
and register-pressure benefit. Production code remains unchanged.

## Complete phase profile

[Matched control/profile/control TG512](phase_profile/RESULTS.md) reconciles
20.668s decode time: verification82.6%, drafting13.8%, rollback0.66%.
Target FFN projections account for approximately48.9% of decode. Captured
reasoning/content and acceptance match all controls; estimated profiling overhead
is0.95%. Next measurement should separate FFN gate/up/down and preparation/GEMM.

## Detailed FFN profile

[Matched gate/up/down profiling](ffn_profile/RESULTS.md): gate/up pooled GEMM
32.34% of decode, down pooled GEMM 15.21%, combined preparation only 1.39%.
Four-token grouped gate/up GEMM alone is 24.90% and is the next measurement
target. Complete captured outputs and acceptance match all controls.
