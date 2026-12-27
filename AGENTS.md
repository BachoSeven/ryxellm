# AGENTS.md — Working Directives & Code Style

Working directives, project boundaries, and experimentation rules for agents collaborating on `xellm`.

## 1. Where Things Are

- **`README.md`**: User-facing showcase only (capabilities, supported models, benchmarks, quick start). No internal kernel flags, experiment logs, or how something was discovered. Update when user-facing capabilities or verified benchmarks change.
- **`ARCHITECTURE.md`**: Execution model, directory tree, module dependency DAG, streaming pipeline, and supported architecture matrix. Update whenever module boundaries or capabilities change.
- **`RESEARCH.md`**: Shared terms, **Part 1 (Intent)**, **Part 2 (Evidence & Dead Ends)**, and **Part 3 (Append-Only Decisions Log)**. **Read it before reversing a documented decision or starting an optimization experiment** so known dead ends are not repeated. Append a concise dated entry (`decision/dead end`, `reason & numbers`, and `what would reopen it`) whenever an experiment yields a durable hardware constraint, negative result, or architectural decision—**never rewrite or delete existing entries**.
- **`TODO.md`**: Open priorities and follow-ups; remove items once merged to `main`.
- **`docs/`**: Detailed benchmark CSVs, plots, and per-initiative optimization plans.

## 2. Intent & Merge Bars

- **Clean-Room & Dependency-Minimal**: Never copy code from external reference codebases (`llama.cpp`, `xenolith`, etc.). Keep the engine standalone C11 + OpenCL C (`libc`, `libm`, `pthreads`, `libdl`, `libreadline`, `libpng`, optional `libze_loader` + `ocloc`, optional `libssl` / `libcrypto` for Hub downloads, stdlib `python3` for build-time codegen).
- **Keep `README.md` Up to Date**: Before merging to `main` or finishing any user-facing change (CLI commands or flags, supported models or quants, interactive UI features, build requirements, or verified benchmarks), review `README.md` and update it in the same branch so user-facing documentation never drifts behind `main`.
- **Exactness First**: Defaults preserve numerical parity with reference FP32 / `llama.cpp`; lossy or unproven speedups stay opt-in. When adding a model or drafter, inspect the upstream Hugging Face `config.json` and model card alongside GGUF metadata (see `docs/ADDING_A_MODEL.md`) and validate new or refactored kernels against exact references (`test_quant`, `test_vision`, `test_qwen4`, or `xellm logits`) before benchmarking or merging.
- **No Unmeasured Regressions**: A change that improves correctness, speed, or simplicity without hurting the others lands cleanly; any trade-off needs numbers and a Decisions Log entry in `RESEARCH.md`.
- **Docs for a Fresh Reader**: Define terms on first use, state decisions as project rules, and never quote conversation history.

## 3. Git & Branching Workflow

- **Separate Feature Branches**: Develop features, refactors, and performance experiments on dedicated branches. Merge into `main` only after `make check`, `make GPU=0 bin/xellm` (and `make HF=0 bin/xellm` when touching `src/hf/` or `Makefile`), relevant benchmarks, and a `README.md` review for user-facing changes pass.
- **Automatic Milestone Commits**: Commit cleanly at completed milestones with concise, descriptive messages. Leave no uncommitted changes in the working tree.

## 4. Code Style & Engineering Principles

- **Module DAG Discipline**: Keep `cli` a strict DAG root, `ui` free of `cli` dependencies, `agent` free of `models`, `core` free of `models` includes (dispatch via `src/core/model_spec.h`), and `gpu` dependent only on leaf `quant.h` / `gguf.h`. Private `*_int.h` headers stay inside their subsystem (except `src/models/* -> src/core/engine_int.h`).
- **Declarative Tables & Tagged-Union ADTs**: Prefer lookup/dispatch tables and X-macros (`XELLM_GPU_KERNELS(X)`, `g_cli_opts[]`, `g_model_specs[]`, `g_tool_table[]`) and tagged-union ADTs (`xellm_gen_ev`, `xellm_parse_event`) over repetitive `if/else` or `switch` ladders.
- **Procedural Generation for Combinatorial Kernels**: Generate Cartesian-product kernel families (`quant × act_mode × tile_m`) via `.tmpl.cl` + stdlib `python3` scripts in `tools/` into `build/gen/` (never committed), or `#include "*.tmpl.inc"`.
- **Readable Names**: Use descriptive `struct`/`typedef` names and struct field names (avoid cryptic 1–3 char struct types or 1–2 char fields); short locals (`e`, `f`, `m`, `c`, `i`, `j`) are fine.
- **Single-Source Sizing & Explicit Contexts**: Use `xellm_arena` (`src/core/arena.h`) for dry-run sizing (`base == NULL`) and aligned slicing (`base != NULL`). Pass explicit config/context structs (`xellm_engine_cfg`, `xellm_tools_ctx`, `xellm_chat_cfg`); parse `XELLM_*` env vars once at init, never in hot loops.
- **Track Non-Test LoC**: When refactoring, aim for compact, net-negative `src/` LoC (excluding `tests/` and `src/vendor/`).
- **Test & Build Integrity**: Run `make check` after changes (0 warnings, 0 failures) and verify `make GPU=0 bin/xellm` whenever touching `src/gpu/` or `Makefile`.

## 5. Performance, Roofline Ceilings & Benchmarking

- **Hardware Baseline & Porting to Other Machines**: Default kernels, thread counts, and native `ngen` paths are tuned for **Intel Core Ultra 7 255H (Arrow Lake-H) + Arc 140T iGPU**. When tuning or porting to another laptop/GPU generation (Meteor Lake, Lunar Lake, discrete Arc, or other AVX2 CPUs), check `xellm doctor`, `docs/plan/MULTI_DEVICE_PLAN.md`, and `RESEARCH.md` before changing dispatch thresholds, tile shapes, or `ngen` guards.
- **Compute Hardware Ceilings First**: Before optimizing a kernel or adding an architecture, compute the roofline ceiling (`tg`: `sustained_DRAM_BW / active_weight_bytes_per_token`; `pp`: `sustained_TFLOPS / FLOPs_per_token`) and check `--profile` phase shares + `RESEARCH.md` dead ends.
- **Serialize All Benchmarks with `flock`**: Wrap real-model and micro-benchmarks in `flock /tmp/xellm-bench.lock <cmd>`. Warm the page cache (`--reps >= 2`, report median) and log package temperature (`coretemp`) when tuning CPU threading, wait modes, or sustained thermals.

## 6. CLI Conventions

- **Declarative Registration**: Register flags in `g_cli_opts[]` (`src/cli/cli_opts.c`) so parsing and per-subcommand `-h` / `--help` stay in sync.
- **Flag Symmetry**: Support paired `--flag` / `--no-flag` (plus `--flag=true|false`) for boolean flags and clean `-h` / `--help` output on every subcommand.
