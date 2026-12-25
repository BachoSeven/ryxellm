# Bonsai MTP: next performance experiments

Date: 2026-11-28. Evidence baseline: `04724c3`; measured binary: `a542772`.
Working branch: `perf/bonsai-mtp-projection`. Status: plan, not measured gains.
This updates the experiment ordering in [the original plan](BONSAI_MTP_EXACT_PLAN.md).
Its exactness constraints still apply. No new experiments are launched by writing
this plan; implementation and measurement are separate milestones.

## Evidence and available performance budget

The [latest FFN profile](../bench/bonsai_mtp_exact/ffn_profile/RESULTS.md) measured
24.89 / 24.87 / 24.88 tok/s for control/profile/control, with identical complete
reasoning and answer text and 352/402 accepted draft tokens. This is one bracket
on one prompt, not a workload-wide performance estimate.

| Measured component | Share of complete decode | Implication |
|---|---:|---|
|Target gate/up pooled GEMM, all batches|32.34%|Largest isolated target|
|Target down pooled GEMM, all batches|15.21%|Second FFN target|
|Four-token gate/up GEMM alone|24.90%|First actual-shape benchmark|
|Four-token down GEMM alone|11.62%|Immediate regression/transfer check|
|Combined FFN preparation|1.39%|Low return for more transform fusion|

The [earlier phase profile](../bench/bonsai_mtp_exact/phase_profile/RESULTS.md)
attributes 82.61% to verification, 13.84% to drafting and 0.66% to rollback.
Nested costs include GDN projections (~16.5%), NextN full-vocabulary head
(7.79%) and NextN trunk (5.83%). These are from a separate run and overlap
the top-level phases; do not add them to the FFN rows above.

Use Amdahl's law to screen ideas: if a component occupies fraction `f` and its
wall time falls by fraction `r`, total speedup is `1 / (1 - f*r)`.
A 20% time reduction in four-token gate/up implies ~5.24% total throughput gain;
20% across both FFN GEMMs implies ~10.5%; 20% in the NextN head implies ~1.58%.
These are conditional budgets, not predictions. Eliminating all measured FFN
preparation would yield only ~1.41%; eliminating rollback, less than 0.7%.

The four-token gate/up and down measurements report 68.56 and 73.47 logical
GB/s respectively. They include pool scheduling and waits, and count minimum
logical weight bytes. They do not measure physical DRAM bandwidth or establish
a bandwidth ceiling. Retire the old 3.44-token/cycle assumption: the measured
yield was 512/160 = 3.20 emitted tokens per draft attempt. Any refreshed roofline
must include actual verify batch mix, fallbacks, draft/catch-up/head costs and
context-dependent traffic; a scan-only bandwidth result is insufficient.

## 1. Build the representative benchmark first

Extend `bench/bench_bonsai_mtp.c` to exercise production `ops_mm`, its grouped
task dispatch and worker pool. Avoid a copied scheduler that can drift from the
application. Keep candidate controls internal to the benchmark until justified.

- Primary shape: two independent gate/up matrices, each input 5120, output
  17408; grouped output 34816; n=4; current PTQ repack and Q8-32 activations.
- Companion: down, input 17408, output 5120. Test n=1/2/3/4/5/8, including
  padded output stride. n=5 covers K=4 verification.
- Measure both complete preparation-plus-GEMM and isolated pooled GEMM. Use
  deterministic synthetic weights, nonuniform scales, and exact output checks.
- Rotate weights through at least four times detected LLC, within a 512 MiB
  allocation cap; report if the cap prevents that. Include cached results only
  as diagnostics. Pre-touch memory and record layout, alignment and page mode.
- Record per-shape latency, spread, logical bytes, worker count and affinity.
  If practical, collect separate diagnostic worker busy/wait times and work
  distribution; keep instrumentation off for promotion timings.
- Optional CPU counters: cycles, instructions, cache misses and available
  memory/stall events. Check event support and multiplexing; do not infer a
  specific bottleneck from generic cache misses alone. Missing permissions
  must not block wall-clock experiments or cause system settings to change.

Deliverable: a reproducible baseline answering whether actual grouped tasks
scale with workers and whether queue imbalance or memory/instruction costs
dominate. No full-model run is needed for this milestone.

## 2. First candidates: scheduling, then prefetch

Keep the existing arithmetic and weight representation. Run these as separate
experiments, each against the same current control:

1. Sweep 6/8/10/12 workers with existing affinity rules and grain settings.
   Inspect the actual CPU mapping on this hybrid CPU. A global worker sweep
   is diagnostic; it does not justify changing the global default. An
   operation-specific worker limit needs its own complete-stage measurement.
2. At the selected worker count, vary guided queue grains around current
   `max_g=64, min_g=16` in `src/ops.c`. Change one bound at a time, preserving
   row/tile alignment and matrix-boundary handling. Compare static partitioning
   only if measured queue overhead motivates it; heterogeneous workers may
   benefit from dynamic balancing.
3. At fixed scheduling, sweep PTQ prefetch distance around the existing
   `RP_PF_BLK=12`, including disabled prefetch. Scope variants to the relevant
   kernel instead of changing every quantization format. Test prefetch hints
   separately only if distance results suggest a useful direction.

Keep a narrowly scoped dispatch choice only after repeated streaming wins and
companion-shape checks. Remeasure any combination; isolated gains do not multiply.
If none wins, record the plateau and move to a different hypothesis.

## 3. Second candidates: shared PTQ kernel or compact layout

Choose between these using step 1 evidence, rather than assuming memory-bound
behavior from logical GB/s:

- **Instruction/unpack scheduling:** retain the 16-row four-token algorithm,
  decode each weight once for all token accumulators, and investigate redundant
  unpack/address work or scheduling around loads. Preserve integer correction,
  scale application, FMA placement and per-output reduction order. Generated
  assembly and wall time must both support the change; fewer spills alone are
  not a win.
- **Compact PTQ repack:** pursue if traffic reduction plausibly outweighs
  additional unpack cost. Prototype the actual gate/up shape first, retaining
  Q8-32 scales and exact integer trits. Compare total storage including scales
  and padding, load/repack time, peak memory, and pooled throughput. Only then
  integrate an explicitly tagged CPU-only layout with opt-in symmetric flags,
  following section B of the original plan. Do not retain two model-sized
  representations merely to simplify the benchmark.

The previous [8x4](../bench/bonsai_mtp_exact/8x4_candidate/RESULTS.md) and
[K-tiled token-pair](../bench/bonsai_mtp_exact/k_tiled_candidate/RESULTS.md)
implementations remain rejected. Both passed exactness but failed streaming
performance. Revisit only with a specific new mechanism and evidence; reducing
register pressure without reducing total work is not sufficient motivation.

Transfer a winning shared kernel to down and GDN projection shapes before
specializing additional code. If FFN work plateaus, split GDN projection
preparation/GEMM by actual shape and batch, then apply the same process.

## 4. Later independent opportunities

**Exact NextN head optimization:** the full-vocabulary head consumes ~7.79%
of decode. Measure its actual batch and catch-up behavior first, then apply
proven PTQ scheduling/layout improvements. Check whether any catch-up-only
logits are computed and discarded; eliminate such work only after demonstrating
that no consumer, confidence decision or state transition depends on it.
Keep the full vocabulary and tie behavior. Confidence scanning is only ~0.22%
of decode, so parallelizing it is low priority and risks changing summation order.

**Fixed draft length tuning:** after fixed-policy kernel work, measure K=1..4
with p_min fixed at 0.5. Instrument per-position draft cost and accepted-prefix
distribution, separating catch-up from new drafts. Rank by measured
`total elapsed time / emitted tokens`, including fallback and rejection cycles;
aggregate acceptance alone cannot select K. Begin with a bounded set of prompts
covering reasoning, code and ordinary text, then confirm the best candidates.
Keep policy comparisons separate from exact kernel comparisons: changing K may
change stochastic RNG consumption. Require greedy equivalence and separate
distribution/state correctness evidence before calling policy tuning lossless.
Adaptive K, threshold tuning and approximate draft heads remain deferred.

## Measurement and promotion gates

1. Warn the user before experiments. Run every benchmark serially under
   `/tmp/lfmolith-perf.lock`; no concurrent builds, tests or model jobs. Confirm
   AC, unchanged performance profile and idle host before/after each run.
2. Pin baseline/candidate commits and compiler flags. Warm up, then run
   control/candidate/control with at least six samples per arm; repeat the
   sequence independently. Retain every raw sample and invalidation reason.
3. Require bitwise operator outputs and relevant logits/recurrent/rollback
   state under fixed policy. Cover tail rows, strides, varied scales, rejection,
   all-accept and next-cycle behavior as appropriate to the changed code.
4. Initial kernel gate: at least 5% faster in the target streaming stage than
   both neighboring controls in both sequences, no >3% companion-batch or
   complete-stage regression. Smaller wins require stronger noise evidence
   and a credible whole-model budget; do not promote cached-only improvements.
5. Run `make check` after implementation milestones. Only passing candidates
   advance to bounded, sequential E2E comparison, with profiling disabled for
   timing. Reuse the TG512 fixture: CPU-only, 10 workers unless worker count
   is the explicit variable, ctx2048, K3, p_min0.5, thinking on, greedy sampling.
   Capture full reasoning/content, token counts and draft/accept traces.
6. Begin E2E with control/candidate/control and repeat a promising bracket.
   Require an improvement exceeding observed control drift; otherwise report
   no demonstrated E2E gain. Qualify a winner on additional prompts and a
   longer-context correctness case before recommending it generally.
7. Record results and rejected variants under `docs/bench/bonsai_mtp_exact/`,
   with configuration, environment, exactness, raw timings and verdict.
   Commit each milestone on a dedicated feature branch. Before merging to
   main, run comparable pp and tg baselines and update README/results plots.

First implementation milestone: the representative grouped gate/up benchmark
and worker-scaling baseline. First optimization experiment: guided scheduling
if that baseline shows scheduling headroom; otherwise prefetch at fixed workers.
