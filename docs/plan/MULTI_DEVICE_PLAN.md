# Multi-Device Specialization & Modular Build Plan

Re-architecture plan for supporting multiple Intel laptop generations with host-specialized binaries, fast compilation (**Meson + Ninja**), minimal dependencies, **`f16` GPU activations by default**, and compile-time switchable models/subsystems.

---

## 1. Hardware Case Studies & Target Tiers

| Case Study | CPU & ISA | Cores / RAM | iGPU & Level Zero Reality | Current `lfmolith` Gaps |
|---|---|---|---|---|
| **ThinkPad T440** (2013) | 4th Gen Haswell-U: **AVX2 + FMA + F16C**, no AVX-VNNI | 2C/4T, 4–12 GiB DDR3L | **HD 4400 (Gen 7.5)** — no Level Zero (`intel-compute-runtime` never supported Gen 7.5) | `dot8_q8_0`, `dot16_q8_0`, and `gemm8_q8_0` (`src/quant.c:1822-1930`) are guarded by `Q_HAVE_VNNI` and fall back to scalar C on AVX2-only CPUs even though `q_dp_u8_i8()` already implements the AVX2 non-VNNI path. |
| **ASUS X541U** (2016–17) | 6th/7th Gen Skylake/Kaby Lake-U: **AVX2 + FMA + F16C**, no AVX-VNNI | 2C/4T, 4–12 GiB DDR4 | **HD 520/620 (Gen 9/9.5, 24 EU)** — dropped from modern `intel-compute-runtime` (NEO) | Same `Q8_0` scalar fallback bug; CPU AVX2 is cleaner and more reliable than legacy Gen 9 drivers. `pool.c` already handles non-CPPC 2C/4T cleanly (picks 2 physical cores). |
| **ThinkPad T14 Gen 3** (2022) | 12th Gen Alder Lake-U (`i5-1235U`, 2P+8E): **AVX-VNNI + AVX2** | 10C/12T, 8 GiB | **Iris Xe ADL GT2 (Gen 12.2 Xe-LP, 80 EU)** — supported by modern Level Zero, **no XMX/DPAS** | Needs non-DPAS **Xe-LP FP16 SIMD GEMM + FlashAttention** to accelerate prefill and MTP verification on the 80 EUs instead of falling back to CPU. |
| **Arrow Lake-H (`255H`)** (2025) | Core Ultra 7 255H (6P+8E+2LP-E): **AVX-VNNI + AVX2** | 16T, LPDDR5x | **Arc 140T (Xe2, `0x7d51`)** — **XMX DPAS** | Current `xmx` path (`--act-f16` default). |

### Three Hardware Tiers
1. **`gpu=none` (CPU AVX2 / AVX-VNNI)**: Haswell–Ice Lake (T440, X541U) and any laptop without Level Zero or `ocloc` (`0 ms` shader compile).
2. **`gpu=xe_lp` (Level Zero SIMD FP16, no DPAS)**: Gen 12.0–12.5 Iris Xe (Tiger Lake, Alder Lake GT2 like T14 Gen 3, Raptor Lake).
3. **`gpu=xmx` (Level Zero XMX DPAS, `f16` default)**: Gen 12.7+ / Xe-HPG / Xe2 (Arc, Meteor Lake, Arrow Lake, Lunar Lake).

---

## 2. Build System & Host Specialization (**Meson + Ninja**)

- Add `meson.build`, `meson_options.txt`, `src/lfm_config.h.in`, and a `<50ms` probe script `tools/probe_hw.py`.
- Preserve minimal dependencies (`libc`, `libm`, `pthreads`, `libdl`, `libreadline`, and optional `libze_loader` via `dlopen` + `ocloc` at build time).
- Keep a thin `Makefile` shim forwarding `make` / `make check` / `make clean` to `meson` + `ninja`.
- **Auto-probe at `meson setup`**:
  - **CPU**: Detects ISA (`avxvnni`, `avx2`, `avx512`, `f16c`, `scalar`) and compiles with `-march=native` + `-Dcpu_dispatch=native` (single winning kernel compiled into the binary; `multi` for unit tests).
  - **Intel iGPU**: Probes PCI device ID and XMX/DPAS capability via sysfs / Level Zero → selects `gpu=xmx`, `gpu=xe_lp`, or `gpu=none`, passing the detected `-device <pci_id>` to `ocloc` instead of hardcoded `0x7d51`.

---

## 3. Older-CPU AVX2 Fix (`src/quant.c`)

- Change `dot8_q8_0`, `dot16_q8_0`, and `gemm8_q8_0` (`src/quant.c:1822-1930`) from `#if defined(__AVX2__) && Q_HAVE_VNNI` to `#if defined(__AVX2__)` using the existing `q_dp_u8_i8()` helper so Haswell/Skylake/Kaby Lake (T440, X541U) run all quant formats (`Q4_0`, `Q4_1`, `Q5_K`, `Q6_K`, `Q8_0`) at full AVX2 speed.

---

## 4. Modular GPU Kernels (`f16` Default)

Split monolithic `src/gpu.cl` (`5,337` lines, `51` kernels) into feature-gated slices under `src/gpu/`:
- `common.cl`: RMSNorm (`f16` default), RoPE, softcap, activations, KV cache pack.
- `short_conv.cl`: compiled only when `lfm3` is enabled.
- `gdn.cl`: compiled only when `qwen35` is enabled.
- **`gpu=xmx`**: `gemm_xmx_f16.cl` + `attn_xmx.cl` by default; `gemm_xmx_q8.cl` / `gemm_xmx_f32.cl` compiled only when `-Dgpu_act=all` (or `q8` / `f32`) is requested.
- **`gpu=xe_lp`**: `gemm_xe_lp_f16.cl` (SLM-tiled SIMD8/16 FP16 MAD GEMM with on-the-fly `Q4_0`/`Q4_1`/`Q5_K`/`Q8_0` dequant, zero DPAS) + `attn_xe_lp.cl` (SIMD FlashAttention) over the existing Level Zero runtime in `src/gpu.c`.

Only enabled `.cl` slices are compiled by `ocloc` into `gpu_spv.h`, minimizing shader compile time and binary size.

---

## 5. Switchable Models & Subsystems (`meson_options.txt`)

Build options generating `src/lfm_config.h`:
- `-Dmodels=lfm3,qwen35,gemma4` (any subset, e.g. `-Dmodels=lfm3` for 4–8 GiB laptops)
- `-Dgpu=auto|xmx|xe_lp|none`
- `-Dgpu_act=f16|q8|f32|all` (default: `f16` for specialized builds, `all` for full test builds)
- `-Dvision=true|false`
- `-Dmtp=true|false`
- `-Dserve=true|false`
- `-Dchat=true|false`

Extract arch-specific GGUF metadata/tensor loading, forward hooks, pre-tokenizers, and tool formats into:
- `src/arch/lfm3.c` (ShortConv + `lfm2` BPE + ChatML tools)
- `src/arch/qwen35.c` (GDN + `qwen2` BPE + Qwen XML tools)
- `src/arch/gemma4.c` (SWA/KV sharing + softcap + `gemma4` BPE + Gemma turn/tool format)

Disabled architectures and subsystems are omitted from Ninja's build graph completely. Attempting to load a disabled GGUF architecture prints a clear build-time-disabled error.

---

## 6. Phased Implementation & Verification

Develop on a dedicated branch `feat/meson-multi-device` before merging to `main`:

1. **Phase 1**: Fix `Q8_0` AVX2 non-VNNI fallback in `src/quant.c`; add `meson.build`, `meson_options.txt`, `tools/probe_hw.py`, `src/lfm_config.h.in`, and thin `Makefile` shim; verify full `meson test` (`make check`) parity.
2. **Phase 2**: Split `src/arch/{lfm3,qwen35,gemma4}.c` and gate `vision`/`mtp`/`serve`/`chat`; verify sub-second minimal builds (`-Dmodels=lfm3 -Dgpu=none -Dvision=false`).
3. **Phase 3**: Split `src/gpu.cl` into modular slices, implement `gpu=xe_lp` (non-DPAS FP16 GEMM & FlashAttention), and wire auto PCI device targeting.
4. **Phase 4**: Verify `xmx`, `xe_lp`, `none`, and simulated Haswell/Skylake (`-mno-avxvnni`) builds via `meson test` + `verify_sycl_oracle.py`, and update `README.md`.
