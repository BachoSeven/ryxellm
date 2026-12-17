# TODO

## Benchmarks & Docs
- [ ] Re-run the full `xellm` vs `llama.cpp` (Vulkan & SYCL) benchmark suite across all supported models (`LFM3`, `Qwen3.5`, `Gemma-4`, `Bonsai-2.5-27B`, `Inkling-2 Mini`, `Qwen4-35B-A3B`) and replace `docs/placeholder.svg` in `README.md` with the refreshed plots.

## Performance Follow-ups
- [ ] Port the AVX2 4×8 register transpose + prefetch (`nvfp4_transpose_8rows`) from `dot8/16_nvfp4` to `gemm8_nvfp4` / `gemm16_nvfp4` (`src/core/quant_gemm.c`) so CPU `B=4` DSpark verification on `NVFP4` recovers past `10.8+ tok/s`.

## Testing & Tooling
- [ ] Headless TUI PTY/`pyte` test harness & MP4 renderer (`docs/TUI_TEST_AND_MP4_PLAN.md`).
