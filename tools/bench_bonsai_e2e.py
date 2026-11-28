#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["altair>=5.4.0", "rich>=13.7.0", "vl-convert-python>=1.7.0"]
# ///
"""Run bench_compare while retaining generated text for exact A/B comparisons.

Accepts the same arguments as tools/bench_compare.py.
Use --compare-dir DIRECTORY to plot the saved comparison runs. Responses are written to
<out-dir>/responses.json after each completed turn. Runs remain sequential.
"""
from __future__ import annotations

import json
from dataclasses import replace
import sys
from pathlib import Path
from typing import Callable, cast

import bench_compare as bench


def plot_comparison(root: Path) -> int:
    traces: list[bench.TgTraceRow] = []
    summaries: list[bench.TgSummaryRow] = []
    colors = ["#94a3b8", "#2563eb", "#64748b", "#0891b2", "#475569"]
    for folder, color in zip(("base1", "optimized1", "base2", "optimized2", "base3"), colors):
        directory = root / folder
        summary = bench.read_tg_summary_csvs(directory.glob("*tg512_summary_*.csv"))
        trace = bench.read_tg_trace_csvs(p for p in directory.glob("*tg512_*.csv") if "summary" not in p.name)
        if not summary or not trace:
            raise ValueError(f"Missing benchmark data: {directory}")
        key = folder + "-mtp"
        bench.BACKEND_LABELS[key] = ("Baseline " if folder.startswith("base") else "Optimized ") + folder[-1]
        bench.BACKEND_COLORS[key] = color
        traces.extend(replace(r, backend=key) for r in trace)
        summaries.extend(replace(r, backend=key) for r in summary)
    chart = bench.build_tg_per_model_chart("Bonsai-27B", traces, 512, tg_summaries=summaries)
    chart = chart.properties(title="Bonsai 27B — TG512 MTP, baseline vs exact projection optimizations")
    bench.render_chart(chart, root / "tg512_compare.png")
    bench.render_chart(chart, root / "tg512_compare.html")
    return 0


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--compare-dir":
        return plot_comparison(Path(sys.argv[2]))
    parser = bench.build_arg_parser()
    parser.epilog = "Also: --compare-dir DIRECTORY renders the saved base1/optimized1/base2/optimized2/base3 comparison."
    args = parser.parse_args()
    responses: list[dict[str, str]] = []
    original = bench.stream_chat_turn

    def capture(host: str, port: int, messages: list[dict[str, str]],
                max_tokens: int, think: bool,
                on_token: Callable[[int, float], None] | None = None) -> dict[str, object]:
        result = original(host, port, messages, max_tokens, think, on_token)
        events = cast(list[tuple[float, str, str]], result["events"])
        responses.append({
            "content": str(result["assistant_text"]),
            "reasoning": "".join(piece for _, phase, piece in events if phase == "think"),
        })
        destination = Path(parsed_out_dir) / "responses.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(responses, ensure_ascii=False, indent=2) + "\n")
        return result

    parsed_out_dir = args.out_dir
    bench.stream_chat_turn = capture
    return bench.main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
