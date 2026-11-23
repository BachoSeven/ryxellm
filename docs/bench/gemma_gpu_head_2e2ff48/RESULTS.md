# Gemma GPU verification-head experiment

Model: `models/unsloth-gemma-4-12b-it-qat-gguf/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`, with its auto-detected companion MTP file. Runs use 14 threads, temperature 0, thinking enabled, a 114-token prompt, 1024 generated tokens, context 2048, and unchanged model-derived draft length and automatic confidence cutoff.

Baseline binary: `18b3ca8`; GPU-head binary: `2e2ff48`. Each pair ran sequentially, baseline then GPU head, with no concurrent tests. The GPU head was automatically enabled in the experimental commit; subsequent branch commits expose the same path through `--gpu-head`, default off.

| Pair | Baseline tok/s | GPU head tok/s |
|---|---:|---:|
| 1 | 17.47 | 16.95 |
| 2 | 18.46 | 18.20 |
| 3 | 17.27 | 16.73 |
| Median | 17.47 | 16.95 |

The GPU head was slower in all three pairs; median throughput declined about 3%. Keep it opt-in. These results do not establish a long-context improvement; 4K-generation benchmarks and broader fusion remain future work. No merge to main was performed.

Each subdirectory retains the full trace and summary CSV for that run. The main TG1024 comparison plot uses pair 1, the median GPU-head run, alongside existing Vulkan/SYCL MTP traces from `f2f85fb3`; those comparison backends were not rerun. A separate initial run measured ordinary decode at 10.71 tok/s.

Reproduce on the final branch (omit `--lfmolith-arg=--gpu-head` for the default CPU output head):

```sh
uv run tools/bench_compare.py --lfmolith-mtp --no-pp \
  --model 'gemma-4-12B QAT UD-Q4_K_XL=models/unsloth-gemma-4-12b-it-qat-gguf/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf' \
  --tg-tokens 1024 --ctx 2048 --threads 14 --no-cache \
  --lfmolith-arg=--gpu-head
```

Validation: `make check` passed with real GPU tests, including supported quantization types, batched output-head parity, normalized hidden-state retention, softcap and threshold behavior.

A 64-token greedy run with prompt `Explain why the sky is blue.` produced identical output with the baseline and the final opt-in GPU head. Both accepted 46/67 drafts (68.7%). This is a smoke check, not exhaustive model parity coverage.
