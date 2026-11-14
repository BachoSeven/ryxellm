# AGENTS.md — Working Directives

Working directives for AI agents collaborating on this repository.

## 1. Git & Branching Workflow

- **Separate Feature Branches**:
  - Always work on dedicated, separate git branches when developing new features, architectural changes, or performance experiments. Merge into `main` only after thorough verification and testing.
- **Automatic Commits**:
  - Always commit changes to git automatically upon completing tasks or milestones. Do not leave uncommitted modifications in the working tree. Write clear, concise commit messages.
- **Benchmarking Before Merge**:
  - Benchmark prompt processing (`pp`) and token generation (`tg`) speeds against established baselines before merging optimization branches to `main`.

## 2. Engineering & Code Integrity

- **Clean Implementation & No Direct Copying**:
  - When consulting external reference codebases (such as `llama.cpp`), do not copy code directly. Maintain a clean, standalone, dependency-minimal implementation.
- **Test Integrity**:
  - Run `make check` after making changes to verify all unit tests and regressions pass cleanly before concluding work.
- **Keep `README.md` Up to Date**:
  - Update `README.md` (supported models/features, build dependencies, test counts, layout table, benchmark tables, and latest `docs/bench/*_compare_*` plots) whenever architectural changes, new capabilities, CLI updates, or verified merges to `main` affect it.

## 3. CLI Design & Conventions

- **Flag Symmetry**:
  - Support positive and negative boolean flag pairs (e.g. `--pin` and `--no-pin`).
- **Help Usage Messages**:
  - Provide dedicated, well-formatted `-h` / `--help` usage messages for all subcommands.
