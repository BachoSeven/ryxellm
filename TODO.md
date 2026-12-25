# TODO

## Model Packaging & Tooling
- [ ] Add an `xellm repack` subcommand to pre-repack GGUF weights into kernel-native layouts on disk (improves `mmap`-ability, lowers RAM footprint, and skips load-time repacking; optionally publish pre-repacked weights on Hugging Face).

## Performance Follow-ups
- [ ] Expand `ngen` fused DPAS kernels to `IQ4_NL` and grouped MoE (`Q4_1`, `IQ4_NL`, `NVFP4`, `Q8_0`) for `Inkling-2 Mini` and `Qwen4-35B-A3B`.
- [ ] Evaluate FP32 post-scaling of `d` in `ngen` `Q4_0`/`Q4_1` kernels to tighten logits parity toward `0/128` argmax mismatches across all models.
- [ ] Port the AVX2 4×8 register transpose + prefetch (`nvfp4_transpose_8rows`) from `dot8/16_nvfp4` to `gemm8_nvfp4` / `gemm16_nvfp4` (`src/core/quant_gemm.c`) so CPU `B=4` DSpark verification on `NVFP4` recovers past `10.8+ tok/s`.
