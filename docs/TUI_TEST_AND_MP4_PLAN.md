# TUI PTY/`pyte` Test Suite & MP4 Renderer Plan

Deferred plan for end-to-end virtual-terminal testing and README `.mp4` video rendering of `lfmolith` TUI scenes.

## 1. UV Project Layout (`tests/tui/`)
- `tests/tui/pyproject.toml`: Python 3.12+ `uv` project with `pyte`, `pillow`, and `pytest` (using system `ffmpeg` for H.264 `.mp4` encoding).
- `tests/tui/vt_runner.py`: Reusable PTY + `pyte.HistoryScreen` harness spawning `./bin/lfmolith debug ...` inside a configurable `cols x rows` PTY (`TIOCSWINSZ`), answering OSC 11 light/dark queries cleanly, feeding ANSI bytes into `pyte` (with 24-bit RGB SGR support), and capturing full `scrollback + viewport` text, per-cell colors/attributes, and timestamped frame snapshots.

## 2. `lfmolith debug` Scene Coverage (`src/cmd_bench.c`, `src/main.c`)
- Add `--display-spec` support to `debug tool-renderer` and `debug edits` (streaming a mix of `SPEC_SRC_NONE`, `SPEC_SRC_MTP`, `SPEC_SRC_NGRAM_MATCH`, and `SPEC_SRC_NGRAM` inside `<think>`, prose, inline code, and fenced code blocks).
- Add a `debug think-scroll` (tall 30-line `<think>` + multi-chunk `pp` vertical-fill progress bar) scene to directly exercise viewport-overflow thinking (`rows = 12 < 30`) and `pp` progress monotonicity.

## 3. Comprehensive PTY Test Suite (`tests/tui/test_tui.py`)
- **`markdown-renderer`** (`light` & `dark`): headings, bold/italic, inline code, fenced code blocks (with language header line), lists, no bg bleed past EOL.
- **`tool-renderer`** (`compact`, `standard`, `full` x `light`, `dark`): hourglass `⧖`/`⧗`, `compact` `"Thought for"`, `standard` 4-line rolling window, `full` uncapped output, `glob_files`/`grep_files`/`read_file` cards, and `think -> text -> tool` blank-line spacing.
- **`edits`** (`compact`, `standard`, `full` x `light`, `dark`): live `edit_file` red-only -> word-level diff with `±1` context (`0` in `compact`), `write_file`, `/diff` (`±2` context, no `@@`), `/ok` (`✓`), and clean line-number gutters.
- **Tall-think scrollback & narrow-terminal regression** (`12x80` and `12x52` PTYs): asserts every thinking line `1..30` appears **exactly once** across `scrollback + viewport` (zero scrollback spam), footer never corrupts content, and progress bars never wrap or jump backwards.
- **`--display-spec` verification**: asserts distinct 24-bit RGB backgrounds for MTP (green), n-gram trigger (light orange), and n-gram accepted (darker orange) inside `<think>`, prose, inline code, and fenced code blocks, with clean EOL resets.
- Run via `uv run --project tests/tui pytest` (`--tps 500` during tests).

## 4. Virtual Terminal -> `.mp4` Renderer (`tests/tui/render_mp4.py`)
- CLI: `uv run --project tests/tui python tests/tui/render_mp4.py <scene> [args...] -o out.mp4 --cols 100 --rows 28 --fps 30 --theme light|dark`.
- Renders each captured `pyte` frame with Pillow (24-bit truecolor fg/bg, bold, dim, monospace TTF + programmatic block-element/braille drawing fallback for `█ ▁..▇ ▧ ╭─╮`) and pipes raw RGB frames to `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) for README-ready `.mp4` clips.
