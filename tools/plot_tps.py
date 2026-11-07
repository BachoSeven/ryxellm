#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=5.4.0",
#     "vl-convert-python>=1.7.0",
# ]
# ///
"""
Generate an Altair throughput (tg & pp tok/s) plot from `lfmolith debug tps` traces.

Supports either plotting existing CSV traces or running the built-in long-running
example workloads directly via `./bin/lfmolith debug tps`:
  1. `think`   — ~16K-token `<think>` reasoning trace (--min-think 8000)
  2. `agentic` — ~16K-context multi-turn `--tools read` agentic exploration
"""

from __future__ import annotations

import argparse
import csv
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import altair as alt

THINK_8K_PROMPT = (
    "Prove step by step whether there exist integers a, b, c with |a|, |b|, |c| <= 15 "
    "such that a^3 + b^3 + c^3 = 42. Check all modular residue classes modulo 9, "
    "modulo 7, and modulo 13, enumerate candidate triples systematically, and verify "
    "every algebraic step carefully."
)

AGENTIC_PROMPTS: tuple[str, ...] = (
    "explore this project",
    (
        "dig deeper into the engine, ShortConv/attention layers, and tokenizer "
        "(reading ~80-line sections with start_line and end_line) and explain the "
        "forward pass in detail"
    ),
    (
        "now explore tests/, tools/, and src/streamer.h (reading ~80-line sections "
        "with start_line and end_line) and audit the streaming renderer and test suite"
    ),
    (
        "finally explore src/quant.c and src/gpu.c (reading ~80-line sections with "
        "start_line and end_line) and compare the quantized CPU and GPU kernels"
    ),
)


@dataclass(frozen=True)
class TelemetryRow:
    task: str
    event: str
    turn_step: int
    gen_tok: int
    ctx_pos: int
    tokens: int
    dt_ms: float
    tps: float
    avg_tps: float
    elapsed_s: float
    phase: str
    detail: str


@dataclass(frozen=True)
class TaskSpec:
    slug: str
    label: str
    csv_path: Path
    cmd: list[str]


def parse_csv_trace(path: Path, task_label: str) -> list[TelemetryRow]:
    rows: list[TelemetryRow] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            event = (raw.get("event") or "").strip()
            if event not in ("pp", "tg"):
                continue
            rows.append(
                TelemetryRow(
                    task=task_label,
                    event=event,
                    turn_step=int(raw["turn_step"]),
                    gen_tok=int(raw["gen_tok"]),
                    ctx_pos=int(raw["ctx_pos"]),
                    tokens=int(raw["tokens"]),
                    dt_ms=float(raw["dt_ms"]),
                    tps=float(raw["tps"]),
                    avg_tps=float(raw["avg_tps"]),
                    elapsed_s=float(raw["elapsed_s"]),
                    phase=(raw.get("phase") or "").strip(),
                    detail=(raw.get("detail") or "").strip(),
                )
            )
    return rows


def run_task_spec(spec: TaskSpec) -> None:
    spec.csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_tty = sys.stderr.isatty()
    sys.stderr.write(f"[{spec.slug}] running: {' '.join(spec.cmd)}\n")
    sys.stderr.flush()

    tg_count = 0
    with (
        spec.csv_path.open("w", encoding="utf-8", newline="") as out_f,
        subprocess.Popen(
            spec.cmd,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        ) as proc,
    ):
        assert proc.stdout is not None
        for line in proc.stdout:
            out_f.write(line)
            out_f.flush()
            if line.startswith("pp,"):
                parts = line.rstrip("\n").split(",")
                if len(parts) >= 11:
                    prefix = "\r\033[2K" if is_tty else ""
                    label = f"{parts[9]}:{parts[10]}" if parts[10] else parts[9]
                    sys.stderr.write(
                        f"{prefix}[{spec.slug}] pp {label} "
                        f"({parts[4]} tok @ {parts[6]} tok/s, ctx {parts[3]})\n"
                    )
                    sys.stderr.flush()
            elif line.startswith("tg,"):
                tg_count += 1
                if is_tty and (tg_count == 1 or tg_count % 64 == 0):
                    parts = line.rstrip("\n").split(",")
                    if len(parts) >= 10:
                        cols = shutil.get_terminal_size((100, 24)).columns
                        msg = (
                            f"[{spec.slug}] tg {parts[2]} tok | ctx {parts[3]} | "
                            f"inst {parts[6]} tok/s | avg {parts[7]} tok/s ({parts[9]})"
                        )
                        if cols > 10 and len(msg) >= cols:
                            msg = msg[: cols - 1]
                        sys.stderr.write(f"\r\033[2K{msg}")
                        sys.stderr.flush()
                elif not is_tty and tg_count % 512 == 0:
                    parts = line.rstrip("\n").split(",")
                    if len(parts) >= 10:
                        sys.stderr.write(
                            f"[{spec.slug}] tg {parts[2]} tok | ctx {parts[3]} | "
                            f"inst {parts[6]} tok/s | avg {parts[7]} tok/s ({parts[9]})\n"
                        )
                        sys.stderr.flush()
        rc = proc.wait()
    end_prefix = "\r\033[2K" if is_tty else ""
    sys.stderr.write(
        f"{end_prefix}[{spec.slug}] saved {spec.csv_path} ({tg_count} tg tokens)\n"
    )
    sys.stderr.flush()
    if rc != 0:
        raise SystemExit(
            f"error: command failed with exit code {rc}: {' '.join(spec.cmd)}"
        )


def git_short_rev() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        rev = res.stdout.strip()
        if rev:
            return rev
    except Exception:
        pass
    return "unknown"


def build_example_specs(
    binary: Path,
    model: Path,
    out_dir: Path,
    which: str,
    min_think_tokens: int,
    max_think_tokens: int,
    extra_args: list[str],
    rev_suffix: str = "",
) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    if which in ("think", "both"):
        specs.append(
            TaskSpec(
                slug="think_8k",
                label=f"Thinking (~{min_think_tokens // 1000}K think)",
                csv_path=out_dir / f"think_8k{rev_suffix}.csv",
                cmd=[
                    str(binary),
                    "debug",
                    "tps",
                    str(model),
                    "--think",
                    "--ctx",
                    str(max(32768, max_think_tokens + 2048)),
                    "-n",
                    str(max_think_tokens),
                    "--min-think",
                    str(min_think_tokens),
                    "-p",
                    THINK_8K_PROMPT,
                    *extra_args,
                ],
            )
        )
    if which in ("agentic", "both"):
        prompt_args = [arg for prompt in AGENTIC_PROMPTS for arg in ("-p", prompt)]
        specs.append(
            TaskSpec(
                slug="agentic_explore",
                label="Agentic (--tools read: explore)",
                csv_path=out_dir / f"agentic_explore{rev_suffix}.csv",
                cmd=[
                    str(binary),
                    "debug",
                    "tps",
                    str(model),
                    "--tools",
                    "read",
                    "--think",
                    "--ctx",
                    str(max(32768, max_think_tokens + 4096)),
                    "--max-pos",
                    str(max_think_tokens),
                    *prompt_args,
                    *extra_args,
                ],
            )
        )
    return specs


def build_chart(
    rows: list[TelemetryRow],
    window: int,
    x_field: str,
    zero_y: bool,
    title: str,
) -> alt.TopLevelMixin:
    alt.data_transformers.disable_max_rows()

    tasks_seen: list[str] = []
    for r in rows:
        if r.task not in tasks_seen:
            tasks_seen.append(r.task)
    multi_task = len(tasks_seen) > 1

    tg_by_seg: dict[tuple[str, int], list[TelemetryRow]] = {}
    pp_rows: list[TelemetryRow] = []
    for r in rows:
        if r.event == "tg":
            tg_by_seg.setdefault((r.task, r.turn_step), []).append(r)
        elif r.event == "pp":
            pp_rows.append(r)

    tg_values: list[dict[str, str | int | float]] = []
    w = max(1, window)
    for (task, step), seg_rows in tg_by_seg.items():
        recent: list[float] = []
        for r in seg_rows:
            recent.append(r.tps)
            if len(recent) > w:
                recent.pop(0)
            tg_values.append(
                {
                    "task": task,
                    "segment": f"{task}#{step}",
                    "turn_step": r.turn_step,
                    "gen_tok": r.gen_tok,
                    "ctx_pos": r.ctx_pos,
                    "elapsed_s": r.elapsed_s,
                    "tps": round(r.tps, 2),
                    "rolling_tps": round(statistics.median(recent), 2),
                    "avg_tps": round(r.avg_tps, 2),
                    "phase": r.phase or "text",
                }
            )

    pp_values: list[dict[str, str | int | float]] = [
        {
            "task": r.task,
            "turn_step": r.turn_step,
            "gen_tok": r.gen_tok,
            "ctx_start": max(0, r.ctx_pos - r.tokens),
            "ctx_pos": r.ctx_pos,
            "elapsed_s": r.elapsed_s,
            "tokens": r.tokens,
            "dt_ms": round(r.dt_ms, 2),
            "tps": round(r.tps, 2),
            "phase": r.phase,
            "label": f"{r.phase}:{r.detail}" if r.detail else r.phase,
        }
        for r in pp_rows
    ]

    x_titles = {
        "ctx_pos": "Context Position (tokens)",
        "gen_tok": "Generated Tokens",
        "elapsed_s": "Elapsed Wall Time (s)",
    }
    x_title = x_titles[x_field]
    color_field = "task:N" if multi_task else "phase:N"
    color_title = "Workload" if multi_task else "Phase"

    tg_data = alt.InlineData(values=tg_values)
    y_scale = alt.Scale(zero=zero_y)

    raw_layer = (
        alt.Chart(tg_data)
        .mark_circle(size=10, opacity=0.16)
        .encode(
            x=alt.X(f"{x_field}:Q", title=x_title),
            y=alt.Y("tps:Q", title="Decode Speed (tg tok/s)", scale=y_scale),
            color=alt.Color(color_field, title=color_title),
        )
    )

    smooth_layer = (
        alt.Chart(tg_data)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X(f"{x_field}:Q", title=x_title),
            y=alt.Y("rolling_tps:Q", title="Decode Speed (tg tok/s)", scale=y_scale),
            color=alt.Color(color_field, title=color_title),
            detail=alt.Detail("segment:N"),
            tooltip=[
                alt.Tooltip("task:N", title="Task"),
                alt.Tooltip("turn_step:Q", title="Step"),
                alt.Tooltip("gen_tok:Q", title="Gen Token"),
                alt.Tooltip("ctx_pos:Q", title="Ctx Pos"),
                alt.Tooltip("rolling_tps:Q", title=f"Rolling Median ({w}) tok/s"),
                alt.Tooltip("tps:Q", title="Inst tok/s"),
                alt.Tooltip("avg_tps:Q", title="Avg tok/s"),
                alt.Tooltip("phase:N", title="Phase"),
            ],
        )
    )

    tg_layers: list[alt.Chart] = [raw_layer, smooth_layer]
    jump_pp_values = [
        p for p in pp_values if p["phase"] == "tool" or int(p["turn_step"]) > 0
    ]
    if jump_pp_values:
        rule_data = alt.InlineData(values=jump_pp_values)
        rule_color = (
            alt.Color("task:N", title="Workload")
            if multi_task
            else alt.value("#6b7280")
        )
        tg_layers.append(
            alt.Chart(rule_data)
            .mark_rule(strokeDash=[4, 4], opacity=0.4)
            .encode(
                x=alt.X(f"{x_field}:Q"),
                color=rule_color,
                tooltip=[
                    alt.Tooltip("task:N", title="Task"),
                    alt.Tooltip("label:N", title="Prefill"),
                    alt.Tooltip("tokens:Q", title="PP Tokens"),
                    alt.Tooltip("tps:Q", title="PP tok/s"),
                    alt.Tooltip("ctx_pos:Q", title="Ctx Pos"),
                ],
            )
        )

    tg_chart = alt.layer(*tg_layers).properties(
        width=920,
        height=320,
        title=f"{title} — Token Generation (rolling median window={w})",
    )

    if not pp_values:
        return tg_chart

    pp_data = alt.InlineData(values=pp_values)
    pp_color = (
        alt.Color("task:N", title="Workload")
        if multi_task
        else alt.Color("label:N", title="Prefill")
    )

    pp_points = (
        alt.Chart(pp_data)
        .mark_circle(opacity=0.88, stroke="#1f2937", strokeWidth=0.8)
        .encode(
            x=alt.X(f"{x_field}:Q", title=x_title),
            y=alt.Y(
                "tps:Q", title="Prefill Speed (pp tok/s)", scale=alt.Scale(zero=True)
            ),
            size=alt.Size(
                "tokens:Q", title="PP Tokens", scale=alt.Scale(range=[45, 360])
            ),
            color=pp_color,
            tooltip=[
                alt.Tooltip("task:N", title="Task"),
                alt.Tooltip("label:N", title="Prefill Event"),
                alt.Tooltip("tokens:Q", title="Tokens"),
                alt.Tooltip("tps:Q", title="PP tok/s"),
                alt.Tooltip("dt_ms:Q", title="Duration (ms)"),
                alt.Tooltip("ctx_pos:Q", title="Ctx Pos After"),
            ],
        )
    )

    pp_layers: list[alt.Chart] = [pp_points]
    if x_field == "ctx_pos":
        pp_spans = (
            alt.Chart(pp_data)
            .mark_rule(strokeWidth=2.5, opacity=0.6)
            .encode(
                x=alt.X("ctx_start:Q", title=x_title),
                x2="ctx_pos:Q",
                y=alt.Y("tps:Q", title="Prefill Speed (pp tok/s)"),
                color=pp_color,
            )
        )
        pp_layers.insert(0, pp_spans)

    pp_chart = alt.layer(*pp_layers).properties(
        width=920,
        height=150,
        title="Prompt & Tool-Response Prefill Throughput (pp tok/s)",
    )

    return alt.vconcat(
        tg_chart,
        pp_chart,
        resolve=alt.Resolve(scale=alt.ScaleResolveMap(x="shared")),
    )


def parse_label_csv(arg: str) -> tuple[str, Path]:
    if "=" in arg:
        label, raw_path = arg.split("=", 1)
        return label.strip(), Path(raw_path.strip())
    p = Path(arg)
    return p.stem, p


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run or load `lfmolith debug tps` traces and render an Altair throughput plot."
    )
    p.add_argument(
        "csv_inputs",
        nargs="*",
        help="Existing CSV trace files (PATH or LABEL=PATH). If omitted, runs --example workloads.",
    )
    p.add_argument(
        "-m",
        "--model",
        type=Path,
        default=Path("models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf"),
        help=(
            "GGUF model path when running --example workloads "
            "(default: models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf)"
        ),
    )
    p.add_argument(
        "--bin",
        dest="binary",
        type=Path,
        default=Path("bin/lfmolith"),
        help="Path to lfmolith binary (default: bin/lfmolith)",
    )
    p.add_argument(
        "--example",
        choices=("think", "agentic", "both"),
        default="both",
        help="Built-in example workload(s) to run when no CSV inputs are given (default: both)",
    )
    p.add_argument(
        "--min-think",
        dest="min_think_tokens",
        type=int,
        default=8000,
        help="Minimum <think> token floor for the thinking example (default: 8000)",
    )
    p.add_argument(
        "--max-tokens",
        "--think-tokens",
        dest="max_think_tokens",
        type=int,
        default=16384,
        help="Target token/context cap for built-in examples (-n for think, --max-pos for agentic; default: 16384)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/tps"),
        help="Directory to store recorded CSV traces (default: docs/tps)",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output plot path (.png, .svg, or .html; default: <out-dir>/tps_plot_<git-rev>.png)",
    )
    p.add_argument(
        "--window",
        type=int,
        default=32,
        help="Rolling median window size in tokens for tg smoothing (default: 32)",
    )
    p.add_argument(
        "--x",
        dest="x_field",
        choices=("ctx_pos", "gen_tok", "elapsed_s"),
        default="ctx_pos",
        help="Horizontal axis metric (default: ctx_pos)",
    )
    p.add_argument(
        "--zero-y",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include zero on the tg tok/s vertical axis (default: --no-zero-y)",
    )
    p.add_argument(
        "--title",
        default="lfmolith Long-Running Throughput",
        help="Plot title prefix",
    )
    p.add_argument(
        "--engine-arg",
        action="append",
        default=[],
        help="Extra flag forwarded to `lfmolith debug tps` (repeatable, e.g. --engine-arg=--no-gpu)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rev = git_short_rev()
    rev_suffix = f"_{rev}" if rev else ""

    traces: list[tuple[str, Path]] = []
    if args.csv_inputs:
        for item in args.csv_inputs:
            traces.append(parse_label_csv(item))
    else:
        if not args.binary.exists():
            raise SystemExit(
                f"error: binary '{args.binary}' not found (run `make` first)"
            )
        if not args.model.exists():
            raise SystemExit(f"error: model '{args.model}' not found")
        specs = build_example_specs(
            binary=args.binary,
            model=args.model,
            out_dir=args.out_dir,
            which=args.example,
            min_think_tokens=args.min_think_tokens,
            max_think_tokens=args.max_think_tokens,
            extra_args=list(args.engine_arg),
            rev_suffix=rev_suffix,
        )
        for spec in specs:
            run_task_spec(spec)
            traces.append((spec.label, spec.csv_path))

    all_rows: list[TelemetryRow] = []
    for label, csv_path in traces:
        all_rows.extend(parse_csv_trace(csv_path, label))

    if not any(r.event == "tg" for r in all_rows):
        raise SystemExit("error: no 'tg' rows found in input CSV traces")

    chart = build_chart(
        rows=all_rows,
        window=args.window,
        x_field=args.x_field,
        zero_y=args.zero_y,
        title=args.title,
    )

    out_path: Path = (
        args.output
        if args.output is not None
        else (args.out_dir / f"tps_plot{rev_suffix}.png")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".png":
        chart.save(str(out_path), scale_factor=2)
    else:
        chart.save(str(out_path))
    sys.stderr.write(f"wrote plot to {out_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
