# AGENTS.md — Working Directives & Code Style

Working directives, code style, and experimentation rules for agents collaborating on `xellm`.
For system layout see [ARCHITECTURE.md](ARCHITECTURE.md); for durable hardware knowledge and past dead ends see [RESEARCH.md](RESEARCH.md).

## 1. Git & Branching Workflow

- **Separate Feature Branches**: Always develop features, refactors, and performance experiments on dedicated git branches. Merge into `main` only after full verification (`make check`, `GPU=0` build check, and relevant benchmarks).
- **Automatic Milestone Commits**: Commit cleanly at completed tasks or milestones with concise, descriptive commit messages. Do not leave uncommitted changes in the working tree.
- **Keep Docs Current**: Keep `README.md` concise and showcase-focused (high-level capabilities, supported models, and plots—not low-level internal flags); update `ARCHITECTURE.md` whenever module boundaries or capabilities change.
- **Append-Only `RESEARCH.md`**: Consult [RESEARCH.md](RESEARCH.md) before starting optimization or architecture experiments so known dead ends are not repeated. Whenever an investigation uncovers durable hardware constraints, verified rules of thumb, or **negative results / dead ends**, append a concise dated entry to `RESEARCH.md` (`### [YYYY-MM-DD] Dead End|Finding: ...` with Target, Attempted, Observed, Takeaway). **Never rewrite or delete existing entries**—if new hardware or a later breakthrough invalidates an earlier entry, append a superseding note referencing it.

## 2. Code Style & Engineering Principles

- **Clean-Room & Dependency-Minimal**: Never copy code directly from external reference codebases (`llama.cpp`, `xenolith`, etc.). Keep the engine standalone C11 + OpenCL C with minimal external dependencies (`libc`, `libm`, `pthreads`, `libdl`, `libreadline`, `libpng`, optional Level Zero `libze_loader` + `ocloc`, stdlib `python3` for build-time codegen).
- **Declarative Tables & Tagged-Union ADTs**:
  - Prefer declarative lookup/dispatch tables and X-macros over repetitive `if/else` or `switch` ladders (e.g., `XELLM_GPU_KERNELS(X)`, `g_cli_opts[]`, `g_arch_ops[]`, `g_tool_table[]`).
  - Use C tagged-union ADTs (`enum kind` + `union { ... }`) to connect composable stages cleanly (e.g., `xellm_gen_ev`, `xellm_parse_event`).
- **Procedural Generation for Combinatorial Kernels**:
  - For Cartesian-product kernel families (`quant × act_mode × tile_m`), use `.tmpl.cl` templates + standalone stdlib `python3` generators under `tools/` emitting into `build/gen/` (never committed), or pure C `#include "*.tmpl.inc"` templates. Keep editor syntax highlighting intact and avoid adding third-party Python/packaging dependencies to `make`.
- **Readable Type & Field Names**: Use descriptive, readable names for `struct`/`typedef` types AND struct fields (avoid cryptic 1–3 char struct types like `fw_t`, `aj_t`, `cur_t`, `*_j_t` or 1–2 char struct fields like `m, s, o, tk, sp, cs`); short local variable names (`e`, `f`, `m`, `c`, `i`, `j`) are fine.
- **Single-Source Sizing & Explicit Contexts**:
  - Use `xellm_arena` (`src/core/arena.h`) for scratch sizing (dry-run `base == NULL`) and aligned slicing (`base != NULL`) so size math and pointer layout cannot drift or alias.
  - Pass explicit config/context structs (`xellm_engine_cfg`, `xellm_tools_ctx`) instead of process-global state; parse `XELLM_*` environment variables once at init, never inside hot per-chunk/per-token loops.
- **Test & Build Integrity**:
  - Run `make check` after changes (0 warnings, 0 failures) and verify `make GPU=0 bin/xellm` whenever touching `src/gpu/` or `Makefile`.

## 3. Performance, Roofline Ceilings & Benchmarking

- **Compute Hardware Ceilings First**: Before optimizing an existing kernel or adding a new model/architecture, calculate the theoretical hardware ceiling first:
  - **Decode (`tg`, memory-bandwidth bound)**: `ceiling_tok_s = sustained_DRAM_BW / active_weight_bytes_per_token`.
  - **Prefill (`pp`, compute bound)**: `ceiling_tok_s = sustained_TFLOPS / FLOPs_per_token`.
  - Use the gap between measured throughput and ceiling (plus `--profile` phase breakdown) to pick high-impact targets instead of guessing.
- **Serialize All Benchmarks with `flock`**:
  - Always wrap real-model and micro-benchmarks in `flock /tmp/xellm-bench.lock <cmd>` so concurrent shells or agents never contend on shared DRAM bandwidth, CPU thermal/turbo budget, or GPU queues.
  - Warm the page cache before trusting timings (`--reps >= 2`, report median); log package temperature (`coretemp`) when tuning CPU threading, wait modes, or sustained thermals.
- **Verify Numerical Parity**:
  - Validate new or refactored GPU/CPU kernels against exact references (`test_quant`, `test_vision`, `test_qwen4`, or `xellm logits`) before benchmarking or merging.
- **Track Non-Test LoC**: When refactoring, aim for compact, net-negative `src/` LoC (excluding `tests/` and `src/vendor/`).

## 4. CLI Conventions

- **Declarative Registration**: Add new flags in `g_cli_opts[]` (`src/cli/cli_opts.c`) so parsing and per-subcommand `-h` / `--help` stay in sync automatically.
- **Flag Symmetry**: Always support paired positive and negative boolean flags (`--flag` and `--no-flag`, plus `--flag=true|false`).
- **Subcommand Help**: Ensure every subcommand provides clean, well-formatted `-h` / `--help` output.
