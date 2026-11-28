# Eight-row x four-token PTQ candidate — rejected

2026-11-28; control 498df14 on perf/bonsai-mtp-projection. Intel Core Ultra 7
255H, AC/performance profile. All timed benchmark invocations serialized via
`flock /tmp/lfmolith-perf.lock`. No model loaded or end-to-end run.

## Implementation and accuracy

The candidate processes each 16-row tile as two specialized eight-row,
four-token calls. It retains the original 2-bit repack, Q8-32 activations,
per-block sigma correction, int-to-float conversion, scales, FMA and reduction
order. The existing four-token operator remains the control.

Extended quantization tests compare the complete candidate output byte-for-byte
against the control, including padded output stride, using the existing random
weights, activation/scale ranges and shapes without altering their RNG sequence.
Candidate CPU quantization suite: **292459 passed, zero failures**. No model
accuracy claim beyond these operator checks.

The eight-row generated function has a 0xe0-byte stack frame, compared with
0x608 in the baseline dispatcher containing the inlined four-token kernel.
This supports lower register pressure; stack-frame size is not a cycle profile.
Candidate assembly is retained in assembly.txt.

## Measurements

Same synthetic harness/workload as the preceding verification-roofline diagnostic:
widths5120/6144/17408, 256 cached rows or 5120 rows rotated through >=96MiB,
1/10 pinned workers, six samples per control-before/candidate/control-after arm,
two independent sequences. Reported milliseconds cover a complete sweep over
all weight banks, not an individual layer. See raw CSVs for every sample.

An initial timing run was discarded conservatively because test compilation
had not been confirmed complete before it began. Only the two isolated runs
below are retained as valid evidence.

### Ten-thread streaming medians, milliseconds

| Width | Sequence | Control before | Candidate | Control after |
|---:|---:|---:|---:|---:|
|5120|1|1.4107|1.3895|1.3939|
|5120|2|1.3708|1.4189|1.3830|
|6144|1|1.4510|1.4572|1.4592|
|6144|2|1.3735|1.4809|1.4252|
|17408|1|1.5684|1.5669|1.4613|
|17408|2|1.4712|1.5346|1.4808|

No shape clears the >5% repeatable-win gate. In sequence2, candidate throughput
is ~3–7% lower than the faster neighboring control. Single-thread cached tiles
improve ~8–9%, but single-thread streaming throughput regresses ~20–29%.
Ten-thread cached results also fail to show repeatable gains against both
controls. Some shape/arm drift is visible; it does not support promotion.

## Decision

**Reject for production.** Lower register pressure is useful only if the whole
kernel improves. The smaller row tile revisits activations and separates the two
weight streams; it also changes available instruction/memory overlap. These are
plausible explanations, not counter-proven causes. Do not conclude that all
register-pressure optimizations will fail, or that stack traffic is free.

No end-to-end test is warranted after failing the kernel gate. The production
kernel is unchanged; no dispatch flag or unused candidate API remains. Retain
candidate.patch so the exact experiment can be reproduced or improved later.
The next experiments should isolate K tiling/interleaving and prefetch behavior
on the existing16-row representation before assuming compact packing will win.

## Reproduction

From an isolated checkout at control498df14, apply candidate.patch, build the
quant/pool objects and tests, then compile:

```sh
git apply docs/bench/bonsai_mtp_exact/8x4_candidate/candidate.patch
make tests/test_quant
LFMX_GPU=0 ./tests/test_quant
cc -O3 -march=native -ffp-contract=off -std=gnu11 -pthread -Isrc \
 docs/bench/bonsai_mtp_exact/8x4_candidate/bench.c \
 build/quant.o build/pool.o -lm -o /tmp/bench_ptq_8x4
flock /tmp/lfmolith-perf.lock /tmp/bench_ptq_8x4 > /tmp/8x4.csv
```

Do not compile or run tests concurrently with timed experiments.

Final validation after restoring production code: `make check` passed all C
suites and three Python tests, including GPU and server regressions.
