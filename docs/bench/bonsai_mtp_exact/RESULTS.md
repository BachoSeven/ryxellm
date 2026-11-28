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
