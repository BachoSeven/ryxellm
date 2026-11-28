# Measure before compact packing: small-batch PTQ verification

2026-11-28, source  f9e1e8e. Core Ultra 7 255H, AC/performance profile
unchanged. Two synthetic benchmark invocations ran sequentially under
`flock /tmp/lfmolith-perf.lock`. No full model or candidate implementation.
Six timed samples per point plus warmup. Identical deterministic packed
weights/activations; 1 and 10 pinned pool workers; cached256row and streaming
5120row matrices, widths5120/6144/17408, token batches1..4.

Streaming rotates banks totaling at least96MiB (>4x24MiB LLC). The scan reads
both the packed payload and scale arrays with SIMD XOR; kernel measurements
use the same guided16row work scheduling. Reported GB/s is logical unique
weight bytes per elapsed time, NOT a hardware-counter DRAM bandwidth reading.
Inputs/outputs and synchronization add traffic/cost. The cached case uses
fewer output groups, so it is not a pure cache-only controlled comparison.
Uniform deterministic synthetic weights are suitable for instruction throughput,
not a numerical-quality evaluation. No new operator needs an accuracy claim.

## Streaming effective GB/s, 10 threads

| Width | Scan first/repeat | n1 | n2 | n3 | n4 |
|---:|---|---|---|---|---|
|5120|112.8/113.7|110.7/107.9|98.5/105.7|85.3/85.5|72.9/71.8|
|6144|115.1/112.9|116.6/112.0|110.4/109.3|87.9/87.4|75.5/75.0|
|17408|119.8/118.4|110.5/114.7|114.7/113.7|97.6/97.1|78.7/81.1|

Single-token decode approaches the scan rate. Four-token verification achieves
only ~63–69% in the repeat. Extra unpacking for denser weights may trade saved
bytes for more pressure on a kernel already below the scan rate. Scan throughput
is an empirical reference, not a demonstrated attainable GEMM ceiling.

The generated four-token path (inlined in gemm16_ptq1_0) has a0x608-byte stack
frame and many YMM stack stores/loads. Source maintains8 final accumulators,
8 per-block float accumulators, plus integer accumulators and unpack temporaries.
This exceeds16 architectural YMM registers. Assembly is retained; stack accesses
support a register-pressure hypothesis but are not a cycle attribution profile.

## Next experiment recommended

Implement an experimental8row x4token kernel with the existing2bit repack and
Q8-32 activations. Preserve per32 sigma correction, conversion, scales, FMA
and reduction order exactly. Four final + four block float accumulators leave
more room for integer accumulators and unpack temporaries. Compare against
current16x4 and two consecutive16x2 calls on identical inputs. The latter is a
diagnostic tradeoff: extra unpacking may still beat spills when weights stay
in cache between calls.

Gate first on bitwise output parity, then no inner-loop vector spills, then
control/candidate/control performance for actual attention/FFN/head dimensions,
n1..5 and1/6/8/10threads. Require >5% complete GEMM stage gains in two sequences,
not merely fewer assembly instructions. Only then run a matched TG512 comparison.
Keep all precision, draft length, acceptance and vocabulary settings unchanged.
Compact packing remains a later independent experiment, especially for n1.

Reproduction from repository root (no model required):

```sh
cc -O3 -march=native -ffp-contract=off -std=gnu11 -pthread -Isrc \
 docs/bench/bonsai_mtp_exact/verify_roofline/bench_ptq_roof.c \
 build/quant.o build/pool.o -lm -o /tmp/bench_ptq_roof
flock /tmp/lfmolith-perf.lock /tmp/bench_ptq_roof > /tmp/ptq-roof.csv
```
