# TODO

## Performance Follow-ups
- [ ] Expand `ngen` fused DPAS kernels (`tools/gen_ngen_q4_1.cpp`) to `Q4_K`, `Q8_0`, and `IQ4_NL` (helps `Qwen4-35B-A3B`, `Inkling-2 Mini`, `LFM3` `Q4_K_M`).
- [ ] Add a `32`-row / `2`-WG `ngen` tile so `pp64` and `pp128` also beat OpenCL (currently gated at `n_tok >= 256`).
- [ ] Evaluate FP32 post-scaling of `d` in `ngen` `Q4_0`/`Q4_1` kernels to tighten logits parity toward `0/128` argmax mismatches across all models.
- [ ] Document or vendor the header-only `ngen` dependency (currently defaults to `NGEN_DIR=/tmp/onednn_ngen/third_party/ngen` with `NGEN=auto`).
- [ ] Port the AVX2 4×8 register transpose + prefetch (`nvfp4_transpose_8rows`) from `dot8/16_nvfp4` to `gemm8_nvfp4` / `gemm16_nvfp4` (`src/core/quant_gemm.c`) so CPU `B=4` DSpark verification on `NVFP4` recovers past `10.8+ tok/s`.

## Testing & Tooling
- [ ] Headless TUI PTY/`pyte` test harness & MP4 renderer (`docs/TUI_TEST_AND_MP4_PLAN.md`).
