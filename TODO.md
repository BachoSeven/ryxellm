# TODO

## Model Packaging & Tooling
- [ ] Add an `xellm repack` subcommand to pre-repack GGUF weights into kernel-native layouts on disk (and optionally publish pre-repacked models on Hugging Face).

  Pre-repacked GGUFs let `xellm` `mmap` kernel-native weights directly from disk instead of repacking into RAM at load time or per chunk—cutting startup time to near-instant, halving peak startup RAM, and improving OS page-cache sharing:
  - **`Qwen4-35B-A3B` (`UD-IQ4_XS`, ~16 GB experts)**: eliminates ~300 ms/chunk of on-the-fly CPU `repack_iq4_xs` during prefill (~+10–25% PP on large chunks) and allows direct `mmap` of repacked experts without doubling RAM.
  - **`Inkling-2 Mini` (`IQ4_NL` / `UD-Q4_K_XL`, ~15 GB experts)**: skips the ~15 GB load-time expert repack copy (cuts startup from several seconds to near-instant and avoids ~15 GB anonymous RAM allocation).
  - **`Bonsai-2.5-27B` (`PTQ1_0`, ~6.5 GB)**: skips load-time trit repacking and enables compact `5-trit/byte` on-disk layout (`7.2 → 5.8 GB` active, ~+20–25% TG bandwidth gain).
  - **Dense `Q4_0` / `Q4_K` / `Q8_0` (`LFM3`, `Qwen3.5`, `Gemma-4`)**: skips load-time dense weight repacking (~1–8 GB RAM saved via clean file-backed `mmap`).

## Performance Follow-ups
- [ ] Expand `ngen` fused DPAS kernels to `IQ4_NL` and grouped MoE (`Q4_1`, `IQ4_NL`, `NVFP4`, `Q8_0`) for `Inkling-2 Mini` and `Qwen4-35B-A3B`.
- [ ] Evaluate FP32 post-scaling of `d` in `ngen` `Q4_0`/`Q4_1` kernels to tighten logits parity toward `0/128` argmax mismatches across all models.
- [ ] Port the AVX2 4×8 register transpose + prefetch (`nvfp4_transpose_8rows`) from `dot8/16_nvfp4` to `gemm8_nvfp4` / `gemm16_nvfp4` (`src/core/quant_gemm.c`) so CPU `B=4` DSpark verification on `NVFP4` recovers past `10.8+ tok/s`.

## Local Search & Grounding
- [ ] Explore a ~5 GB lossless, compressed exact-search web snapshot (curated Stack Exchange + Wikipedia + arXiv + FineWeb-Edu) for fast offline search grounding — e.g., an infini-gram–style `O(m)` backward-search self-index using an FM-Index / run-length BWT (`r`-index) over Re-Pair/BPE phrase IDs (~0.15–0.4× raw text, fitting ~15–30+ GB of clean text into ~5 GB).
