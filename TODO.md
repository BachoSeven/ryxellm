# TODO

## Paused Work — `feat/nvfp4-dspark` (2026-12-05, commit `d1f18ad`)

Branch `feat/nvfp4-dspark` (ahead of `main` `ff7b24d`, `make check` passing) has `GT_NVFP4` (+ per-expert `.scale`), native lossless `GT_BF16` GEMM, `DSpark` (`dflash` + Markov context RNN) with auto-discovery/`--spec` priority, and `xenolith`-inspired MoE optimizations (`--repack-exps=auto|off|core|all`, `slm8`/`slm16` XMX, double-buffered staging, GPU routing + indirect grouped MoE GEMM, AVX2 4×8 transpose for `dot8/16_nvfp4`).

Verified `Inkling-2-Mini-UD-Q4_K_XL` benchmarks (`docs/bench/inkling2_mini_q4kxl_compare_{pp,tg,tg_dspark}.png`):
- **PP1024**: `112.4 tok/s` (vs `llama.cpp` Vulkan `64.7`, SYCL `21.7`)
- **TG256**: `14.29 tok/s` (vs Vulkan `7.86`, SYCL `4.02`)

### Next Steps
- [ ] Port the AVX2 4×8 register transpose + prefetch from `dot8/16_nvfp4` to `gemm16_nvfp4` (`src/quant.c`) so CPU `B=4` DSpark verify (`7.74 tok/s`) recovers past `10.8+ tok/s`.
- [ ] Update `README.md` (supported quants/features, CLI flags `--dspark*`/`--mtp-path`/`--repack-exps`, test counts, Inkling-2-Mini benchmark table & `docs/bench/inkling2_mini_q4kxl_compare_*` plots).
- [ ] Merge `feat/nvfp4-dspark` into `main` after final `make check` and reinstall `lfmolith` to `PATH` if needed.

## Deferred
- [ ] Headless TUI PTY/`pyte` test harness & MP4 renderer (`docs/TUI_TEST_AND_MP4_PLAN.md`).
