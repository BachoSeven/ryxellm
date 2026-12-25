# Bonsai TG512 end-to-end MTP comparison

Measured 2026-11-28. Intel Core Ultra 7 255H, AC power, performance profile
unchanged throughout. All jobs ran sequentially under
`flock /tmp/lfmolith-perf.lock`; no concurrent model or microbenchmark jobs.

Baseline `f19d205` precedes both projection optimizations. Candidate `8e3c308`
includes exact batched FP32 alpha/beta projection and normalized-input reuse.
The inference source difference is confined to `engine.c` and `ops.c`.
Both binaries built with the same repository defaults (`-O3 -march=native`,
`-ffp-contract=off`). Baseline checkout: `/tmp/lfmolith-mtp-e2e-base`.

## Configuration

Local `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`; CPU-only, 10 threads,
MTP draft length 3, p_min 0.5, context 2048, thinking enabled. The standard
bench_compare technical-monograph prompt contains 105 tokens. Each fresh
server generates 512 tokens, temperature 0, top_k 1, repeat penalty 1,
ignore_eos enabled. Context ends at 617 tokens. No pp sweep.

## Results

| Execution order | Revision | Decode tok/s | Prompt tok/s |
|---|---|---:|---:|
| Baseline 1 | f19d205 | 24.65 | 45.28 |
| Optimized 1 | 8e3c308 | 24.36 | 44.53 |
| Baseline 2 | f19d205 | 24.88 | 45.05 |
| Optimized 2 | 8e3c308 | 24.40 | 44.94 |
| Baseline 3 | f19d205 | 24.59 | 43.61 |

Baseline median: **24.65 tok/s**; candidate median: **24.38 tok/s**,
**-1.10%**. This small exploratory set establishes no end-to-end speedup and
is insufficient to establish a statistically significant regression. The
39–53% synthetic preparation-stage gain does not translate into a measurable
TG512 benefit here. Do not multiply stage gains into model-speed predictions.

![TG512 comparison](tg512_compare.png)

The complete captured reasoning and answer text match exactly between baseline
3 and optimized 2. Both used 352/402 accepted draft tokens (87.6%); the other
server logs record the same acceptance. The first baseline had timing capture
only. Early response captures omitted reasoning; only the final captured pair
is used for complete-output equality. This is one prompt/context qualification,
not a long-context or stochastic-distribution guarantee.

Raw traces/summaries remain in each run directory. `comparison.json` contains
metrics and response hashes; final `responses.json` files contain separate
reasoning/content strings. `server.txt` retains request statistics. No server
remained running after the harness completed. The temporary baseline checkout
is retained for reproduction; the main working tree was never switched for runs.

## Reproduction

Originally run via the retired `tools/bench_bonsai_e2e.py` wrapper around `tools/bench_compare.py`; equivalent current command:

```sh
flock /tmp/xellm-bench.lock uv run --script tools/bench_compare.py \
  --model Bonsai-27B=models/prism-ml-ternary-bonsai-2.5-27b-gguf/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --xellm bin/xellm --no-xellm --xellm-mtp --no-pp \
  --tg-tokens 512 --ctx 2048 --threads 10 --no-cache \
  --out-dir docs/bench/bonsai_mtp_exact/e2e/optimized2 \
  --xellm-arg=--no-gpu --xellm-arg=--mtp-draft --xellm-arg=3 \
  --xellm-arg=--mtp-p-min --xellm-arg=0.5
```

Use the baseline binary and a distinct output directory for control runs.
Reusing these exact output directories with --no-cache overwrites their data.
