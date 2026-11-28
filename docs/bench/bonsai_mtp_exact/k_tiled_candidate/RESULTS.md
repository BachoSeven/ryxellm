# K-tiled two-token verification — rejected

2026-11-28. Control2450b8f; Core Ultra 7 255H, AC/performance profile.
No power settings changed. Four tile sizes benchmarked strictly sequentially
under `flock /tmp/lfmolith-perf.lock`. No full-model runs.

## Candidate and exactness

Partition the four-token operator into two two-token groups within each K tile.
Adapt the existing two-token kernel to accept a K-block range and carry final
accumulators between tiles by exact FP32 stores/loads. Do not sum independent
tile results: that would change reduction order. Weight layout, Q8-32 scales,
sigma correction, per-block FMA order and nonlinear behavior remain unchanged.

Test tile sizes128/512/1024/2048/4096 inputs against the original four-token
operator byte-for-byte, including padded output strides and existing randomized
weights/activations. Candidate CPU quantization suite:292491 passed, zero
failures. The test RNG sequence is unchanged.

## Synthetic performance

Same harness as preceding diagnostic: input widths5120/6144/17408,256cached
rows or5120rows with rotating weight banks totaling>=96MiB,1/10pinned workers.
Warmup plus six samples per control/candidate/control arm. Each CSV retains all
points. Timings below are median milliseconds per streaming weight-set sweep
with10workers, not a model-layer latency.

| K tile | Width | Control before | Candidate | Control after |
|---:|---:|---:|---:|---:|
|512|5120|1.415|1.511|1.396|
|512|6144|1.468|1.567|1.471|
|512|17408|1.439|1.615|1.486|
|1024|5120|1.445|1.522|1.413|
|1024|6144|1.444|1.584|1.443|
|1024|17408|1.492|1.601|1.497|
|2048|5120|1.464|1.524|1.430|
|2048|6144|1.501|1.553|1.450|
|2048|17408|1.519|1.648|1.452|
|4096|5120|1.417|1.517|1.414|
|4096|6144|1.409|1.606|1.450|
|4096|17408|1.485|1.655|1.506|

All candidates fail the initial promotion gate (~6–12% lower streaming throughput
than the faster neighboring control). No additional confirmation sweep or E2E
run is needed to reject this implementation. This does not establish that all
K tiling is ineffective.

## Interpretation and disposition

Splitting the token batch reduces live accumulators but decodes each weight
twice. Cache reuse avoids another DRAM fetch only if the tile remains resident;
it cannot eliminate unpacking instructions and additional accumulator stores.
The data show no net benefit; instruction-level causes were not isolated by
hardware counters. Do not publish fewer registers as a speedup by itself.

Production sources and tests were restored exactly to the starting revision.
The candidate patch is retained solely for reproducibility. Do not enable this
variant or run a model-level throughput comparison expecting a gain. No precision
or inference behavior change remains in the production binary.

## Reproduction

In an isolated control checkout with the retained experiment files available:

```sh
git apply docs/bench/bonsai_mtp_exact/k_tiled_candidate/candidate.patch
make tests/test_quant
LFMX_GPU=0 ./tests/test_quant
cc -O3 -march=native -ffp-contract=off -std=gnu11 -pthread -Isrc \
 docs/bench/bonsai_mtp_exact/k_tiled_candidate/bench.c \
 build/quant.o build/pool.o -lm -o /tmp/bench_ptq_tiled4
# Argument is count of128-input blocks, so8means1024input values.
flock /tmp/lfmolith-perf.lock /tmp/bench_ptq_tiled4 8 > /tmp/tiled4.csv
```

Do not overlap builds/tests with timed experiments.

Final `make check` passed after production sources were restored, including
GPU/server regressions and all three Python tests.
