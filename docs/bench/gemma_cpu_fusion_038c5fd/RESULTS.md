# CPU assistant FFN fusion and MTP profiling

Two GPT-6.1 Terra agents implemented profiling and CPU fusion separately. All builds, tests, model runs and benchmarks used the same `flock /tmp/lfmolith-perf.lock` lock. Model and companion weights came from `./models/unsloth-gemma-4-12b-it-qat-gguf/`. Draft count and confidence defaults were unchanged; GPU output head remained off.

The helper pairs gate/up matvecs with GELU/SiLU and Q8 quantization in one pool operation. Each worker owns separate Q8 output blocks; input activations remain untouched. Engine scratch pointers and strides are restored after down projection. Reference, unsupported and GPU-routed execution retain the original implementation.

## Measurements

TG1024: 14 threads, temperature 0, thinking enabled, context 2048, 114-token prompt. Baseline binary `3244eef`; experimental always-fused binary `038c5fd`. The final branch gates the identical helper behind `LFMX_MTP_FUSED_FFN=1`, default off; `0` disables it.

| Run | Baseline tok/s | Fusion tok/s |
|---|---:|---:|
| Initial | 14.97 | 19.08 |
| Fresh immediate pair | 23.15 | 21.39 |

Conditions varied substantially between initial measurements; do not interpret their difference as an optimization gain. The immediate pair showed fusion about 7.6% slower, so it remains opt-in. These are exploratory single pairs, not a statistically established speedup or regression estimate. No merge to main or long-context performance claim was made.

Subdirectories retain all run traces/summaries. The main comparison plot uses the fresh fusion trace and historical llama.cpp Vulkan/SYCL traces; the comparison backends were not rerun.

## Profiling findings

`run --mtp --profile` now reports drafting/accept calls, verification batch-size counts and wall-time phase totals. The short pre-fusion greedy profile recorded assistant layers/pre-projection 116 ms, assistant vocabulary head 113 ms, verification trunk/bookkeeping 2596 ms and verification head 109 ms. Thus verification trunk work is the primary next target; its existing operator breakdown attributes roughly half of profiled execution to FFN matrix work.

Assistant phase timings are Gemma-specific and exclude post-projection, argmax and confidence scanning. Existing operator profiling synchronizes GPU work and affects execution time; benchmark runs were unprofiled. Verification counters include every successful speculative-forward call with MTP enabled, including combined n-gram use. The normal CLI acceptance statistic is authoritative at EOS boundaries. Saved profile files are illustrative and are not a matched microbenchmark pair.

## Validation and reproduction

`make check` passed, including exact Q8 block-field parity for Q4_0/Q4_1/Q5_K/Q8_0, GELU/SiLU and one/four threads, plus preservation of input activations. A 64-token greedy model run produced identical text before/after, with 46/67 accepted draft tokens in both paths.

```sh
flock /tmp/lfmolith-perf.lock env LFMX_MTP_FUSED_FFN=1 \
  bin/lfmolith run models/unsloth-gemma-4-12b-it-qat-gguf/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  --mtp --temp 0 --profile -p 'Explain why the sky is blue.' -n 64
```

For TG1024, use the existing `tools/bench_compare.py --lfmolith-mtp --no-pp --tg-tokens 1024 --ctx 2048 --threads 14 --no-cache --model <same-model>` under the same lock, with `LFMX_MTP_FUSED_FFN=1` for the experiment and `0` for baseline.
