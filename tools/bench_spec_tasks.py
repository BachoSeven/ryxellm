#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=5.4.0",
#     "vl-convert-python>=1.7.0",
# ]
# ///
"""
Task-segmented speculative decoding benchmark for xellm:
compares Standard vs n-gram vs DSpark vs n-gram + DSpark across 1,024-token tasks,
recording per-token traces and plotting smooth round-normalized tok/s over context.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import altair as alt

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "bench"

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"
FONT_MONO = "Iosevka, ui-monospace, SFMono-Regular, Menlo, monospace"

RING_BUF_CODE = """\
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t *data;
    size_t capacity;
    size_t head;
    size_t tail;
    size_t count;
} ring_buf_t;

bool ring_buf_init(ring_buf_t *rb, size_t capacity) {
    rb->data = (uint8_t *)malloc(capacity);
    if (!rb->data) return false;
    rb->capacity = capacity;
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;
    return true;
}

void ring_buf_free(ring_buf_t *rb) {
    free(rb->data);
    rb->data = NULL;
    rb->capacity = rb->head = rb->tail = rb->count = 0;
}

bool ring_buf_push(ring_buf_t *rb, uint8_t val) {
    if (rb->count == rb->capacity) return false;
    rb->data[rb->head] = val;
    rb->head = (rb->head + 1) % rb->capacity;
    rb->count++;
    return true;
}

bool ring_buf_pop(ring_buf_t *rb, uint8_t *out) {
    if (rb->count == 0) return false;
    *out = rb->data[rb->tail];
    rb->tail = (rb->tail + 1) % rb->capacity;
    rb->count--;
    return true;
}

size_t ring_buf_write(ring_buf_t *rb, const uint8_t *src, size_t len) {
    size_t written = 0;
    while (written < len && ring_buf_push(rb, src[written])) written++;
    return written;
}

size_t ring_buf_read(ring_buf_t *rb, uint8_t *dst, size_t len) {
    size_t read = 0;
    while (read < len && ring_buf_pop(rb, &dst[read])) read++;
    return read;
}
"""

TASKS = [
    (
        "Prose (open-ended)",
        "Write a thorough, highly detailed technical monograph analyzing deterministic "
        "systems programming in C and modern hardware performance. Cover memory layouts, "
        "cache-line alignment, SIMD vectorization (AVX2, AVX-VNNI), matrix tiling, "
        "ring buffers, lock-free queues, allocator design, profiling methodology, and "
        "120 numbered engineering principles with concrete numerical examples, worked "
        "formulas, and trade-offs for every single item. Do not summarize, skip, or "
        "abbreviate any item.",
    ),
    (
        "Code (from scratch)",
        "Write a complete, standalone C11 implementation of quicksort, mergesort, "
        "heapsort, and an open-addressing hash table with thorough comments and a "
        "main() test harness. Output only code.",
    ),
    (
        "Code (refactor / edit)",
        "Refactor the following C11 ring buffer implementation into a complete file. "
        "Keep every existing struct and function name (`ring_buf_t`, `ring_buf_init`, "
        "`ring_buf_free`, `ring_buf_push`, `ring_buf_pop`, `ring_buf_write`, "
        "`ring_buf_read`), add `ring_buf_peek`, `ring_buf_clear`, `ring_buf_resize`, "
        "add NULL/bounds checks returning an explicit `ring_err_t` status enum, "
        "optimize `ring_buf_write` and `ring_buf_read` with two-part `memcpy`, and "
        "append a thorough `main()` unit test suite.\n\n```c\n" + RING_BUF_CODE + "```",
    ),
    (
        "Structured JSON",
        "Generate a valid JSON array of 20 synthetic Linux laptop hardware benchmark "
        "records. Each object must have the exact keys: `id`, `cpu`, `igpu`, "
        "`ram_gb`, `ram_bw_gbs`, `model`, `quant`, `pp1024_tps`, `tg1024_tps`, "
        "`spec_method`, `spec_tg1024_tps`, `notes`. Fill all 20 entries with "
        "consistent, realistic values. Output only JSON.",
    ),
]

MODES = [
    ("Standard", ["--no-spec", "--no-ngram", "--no-dspark"]),
    ("n-gram", ["--no-spec", "--ngram", "--no-dspark"]),
    ("DSpark", ["--no-spec", "--no-ngram", "--dspark"]),
    ("n-gram + DSpark", ["--spec"]),
]

MODE_COLORS = {
    "Standard": "#2563eb",
    "n-gram": "#0d9488",
    "DSpark": "#7c3aed",
    "n-gram + DSpark": "#db2777",
}


def git_short_rev() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()


def distribute_rounds(raw_dts: list[float], burst_thresh_ms: float = 2.0) -> list[float]:
    """Spread each speculative round's wall time evenly across its accepted burst tokens.

    In SSE streaming, a speculative round accepting k tokens emits 1 token after
    T_round ms followed by k-1 burst tokens at ~0.05 ms each. Distributing T_round
    evenly (T_round / k per token) preserves exact total elapsed time and exact
    per-round throughput while removing artificial burst spikes.
    """
    if not raw_dts:
        return []
    out = [0.0] * len(raw_dts)
    i = 0
    n = len(raw_dts)
    while i < n:
        j = i + 1
        total = raw_dts[i]
        while j < n and raw_dts[j] < burst_thresh_ms:
            total += raw_dts[j]
            j += 1
        per_tok = total / (j - i)
        for k in range(i, j):
            out[k] = per_tok
        i = j
    return out


def compute_series(raw_dts: list[float], window: int = 64) -> tuple[list[float], list[float], list[float]]:
    """Return (dt_eff_ms, rolling_tps, avg_tps) for each generated token."""
    eff = distribute_rounds(raw_dts)
    rolling: list[float] = []
    avg: list[float] = []
    cum_ms = 0.0
    win_ms = 0.0
    for idx, dt in enumerate(eff):
        cum_ms += dt
        win_ms += dt
        if idx >= window:
            win_ms -= eff[idx - window]
        w_len = min(idx + 1, window)
        rolling.append((w_len * 1000.0 / win_ms) if win_ms > 0 else 0.0)
        avg.append(((idx + 1) * 1000.0 / cum_ms) if cum_ms > 0 else 0.0)
    return eff, rolling, avg


def run_mode(
    xellm_bin: str,
    model_spec: str,
    mode_name: str,
    flags: list[str],
    max_tokens: int,
    port: int,
    extra_args: list[str],
) -> tuple[list[dict], list[dict]]:
    cmd = [
        xellm_bin,
        "serve",
        model_spec,
        "--no-kv-cache",
        "--port",
        str(port),
        *flags,
        *extra_args,
    ]
    srv = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    summary_rows: list[dict] = []
    trace_rows: list[dict] = []
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1)
                break
            except Exception:
                if srv.poll() is not None:
                    out = srv.stdout.read() if srv.stdout else ""
                    raise RuntimeError(f"xellm serve exited early:\n{out}")
                time.sleep(0.25)
        else:
            raise RuntimeError("xellm serve did not become ready in time")

        warm_body = json.dumps({
            "model": "xellm",
            "messages": [{"role": "user", "content": "Say ok."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": False,
        }).encode()
        urllib.request.urlopen(
            urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=warm_body,
                headers={"Content-Type": "application/json"},
            ),
            timeout=60,
        ).read()

        for task_name, prompt in TASKS:
            body = json.dumps({
                "model": "xellm",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            raw_dts: list[float] = []
            phases: list[str] = []
            t_prev = None
            t_first = None
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    obj = json.loads(line[6:])
                    delta = obj["choices"][0].get("delta", {})
                    txt = delta.get("reasoning_content") or delta.get("content") or ""
                    if not txt:
                        continue
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                        dt_ms = 0.0
                    else:
                        dt_ms = (now - t_prev) * 1000.0
                    t_prev = now
                    phase = "think" if delta.get("reasoning_content") else "answer"
                    raw_dts.append(dt_ms)
                    phases.append(phase)

            n_tok = len(raw_dts)
            elapsed = (t_prev - t_first) if (t_first and t_prev and t_prev > t_first) else 1.0
            tg_tps = (n_tok - 1) / elapsed if n_tok > 1 else 0.0
            # Replace token 0's 0.0 ms with the mean token time so cumulative avg matches tg_tps
            if n_tok > 1:
                raw_dts[0] = (elapsed * 1000.0) / (n_tok - 1)
            eff_dts, rolling_tps, avg_tps = compute_series(raw_dts, window=64)

            print(
                f"[{mode_name:15s}] {task_name:22s}: {tg_tps:6.2f} tok/s ({n_tok} tok in {elapsed:.2f}s)",
                flush=True,
            )
            summary_rows.append({
                "mode": mode_name,
                "task": task_name,
                "tokens": n_tok,
                "elapsed_s": round(elapsed, 3),
                "tg_tps": round(tg_tps, 2),
            })
            for i in range(n_tok):
                trace_rows.append({
                    "mode": mode_name,
                    "task": task_name,
                    "gen_tok": i + 1,
                    "dt_ms": round(raw_dts[i], 3),
                    "dt_eff_ms": round(eff_dts[i], 3),
                    "rolling_tps": round(rolling_tps[i], 2),
                    "avg_tps": round(avg_tps[i], 2),
                    "phase": phases[i],
                })
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=5)
    return summary_rows, trace_rows


def _deoverlap_labels(items: list[dict], min_gap: float) -> list[dict]:
    """Nudge end-of-line label y-positions apart so close series stay readable."""
    ordered = sorted(items, key=lambda d: d["y"])
    placed = [dict(d, y_lbl=d["y"]) for d in ordered]
    for i in range(1, len(placed)):
        if placed[i]["y_lbl"] - placed[i - 1]["y_lbl"] < min_gap:
            placed[i]["y_lbl"] = placed[i - 1]["y_lbl"] + min_gap
    return placed


def render_chart(
    trace_rows: list[dict],
    out_png: Path,
    title: str,
    subtitle: str,
    max_tokens: int,
) -> None:
    mode_order = [m[0] for m in MODES]
    color_scale = alt.Scale(domain=mode_order, range=[MODE_COLORS[m] for m in mode_order])

    # Downsample plotted points every 4 tokens (keeping first and last) for crisp rendering
    by_task: dict[str, list[dict]] = {t[0]: [] for t in TASKS}
    for r in trace_rows:
        by_task[r["task"]].append(r)

    panels: list[alt.Chart] = []
    for task_name, _ in TASKS:
        rows = by_task[task_name]
        # Skip initial warmup wobble (<16 tokens) for rolling line y-axis scaling
        steady_vals = [
            float(r["rolling_tps"]) for r in rows if int(r["gen_tok"]) >= 32
        ] + [float(r["avg_tps"]) for r in rows if int(r["gen_tok"]) >= 32]
        y_top = max(steady_vals) if steady_vals else 140.0
        y_max = max(120.0, ((int(y_top) // 20) + 1) * 20.0)
        y_min = 40.0

        sampled = [
            r
            for r in rows
            if int(r["gen_tok"]) >= 16
            and (int(r["gen_tok"]) % 4 == 0 or int(r["gen_tok"]) == max_tokens)
        ]

        # Build right-side end labels
        end_items = []
        for mode_name in mode_order:
            m_rows = [r for r in rows if r["mode"] == mode_name]
            if not m_rows:
                continue
            last = m_rows[-1]
            final_tps = float(last["avg_tps"])
            end_items.append({
                "mode": mode_name,
                "x": int(last["gen_tok"]) + 14,
                "y": final_tps,
                "label": f"{mode_name} · {final_tps:.1f}",
            })
        end_labels = _deoverlap_labels(end_items, min_gap=(y_max - y_min) * 0.085)

        x_enc = alt.X(
            "gen_tok:Q",
            title="Generated Tokens",
            scale=alt.Scale(domain=[0, max_tokens + 240]),
            axis=alt.Axis(
                values=[0, 200, 400, 600, 800, 1000],
                labelFont=FONT_MONO,
                labelFontSize=10,
                titleFont=FONT_SANS,
                titleFontSize=10,
                titleColor="#475569",
                gridColor="#f1f5f9",
            ),
        )
        y_enc = alt.Y(
            "avg_tps:Q",
            title="Decode (tok/s)",
            scale=alt.Scale(domain=[y_min, y_max], clamp=True),
            axis=alt.Axis(
                labelFont=FONT_MONO,
                labelFontSize=10,
                titleFont=FONT_SANS,
                titleFontSize=10,
                titleColor="#475569",
                gridColor="#e2e8f0",
            ),
        )

        # Faint 64-token round-normalized rolling throughput
        rolling_line = (
            alt.Chart(alt.Data(values=sampled))
            .mark_line(strokeWidth=1.1, opacity=0.28)
            .encode(
                x=x_enc,
                y=alt.Y("rolling_tps:Q", scale=alt.Scale(domain=[y_min, y_max], clamp=True)),
                color=alt.Color("mode:N", scale=color_scale, legend=None),
            )
        )

        # Bold cumulative average throughput
        avg_line = (
            alt.Chart(alt.Data(values=sampled))
            .mark_line(strokeWidth=2.2)
            .encode(
                x=x_enc,
                y=y_enc,
                color=alt.Color("mode:N", scale=color_scale, legend=None),
            )
        )

        # Direct right-hand labels
        lbl_layer = (
            alt.Chart(alt.Data(values=end_labels))
            .mark_text(
                align="left",
                baseline="middle",
                font=FONT_SANS,
                fontSize=10.5,
                fontWeight="bold",
            )
            .encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=[0, max_tokens + 240])),
                y=alt.Y("y_lbl:Q", scale=alt.Scale(domain=[y_min, y_max])),
                text="label:N",
                color=alt.Color("mode:N", scale=color_scale, legend=None),
            )
        )

        panel = (rolling_line + avg_line + lbl_layer).properties(
            width=430,
            height=205,
            title=alt.Title(
                text=task_name,
                anchor="start",
                font=FONT_SANS,
                fontSize=12.5,
                fontWeight="bold",
                color="#0f172a",
                offset=6,
            ),
        )
        panels.append(panel)

    grid = (
        alt.vconcat(
            alt.hconcat(panels[0], panels[1], spacing=24),
            alt.hconcat(panels[2], panels[3], spacing=24),
            spacing=22,
        )
        .properties(
            title=alt.Title(
                text=title,
                subtitle=subtitle,
                anchor="start",
                font=FONT_SANS,
                fontSize=15,
                fontWeight="bold",
                color="#0f172a",
                subtitleFont=FONT_SANS,
                subtitleFontSize=11,
                subtitleColor="#475569",
                offset=12,
            )
        )
        .configure_view(stroke=None)
        .configure_axis(domainColor="#cbd5e1")
    )

    grid.save(str(out_png), scale_factor=2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xellm", default=str(REPO_ROOT / "bin" / "xellm"))
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B-GGUF:QAD-Q4_0")
    ap.add_argument("--label", default="LFM3-1.7B Q4_0")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--port", type=int, default=19933)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--replot-trace", type=Path, default=None)
    ap.add_argument("--extra-arg", action="append", default=[])
    args = ap.parse_args()

    commit = git_short_rev()
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    slug = args.label.replace(" ", "_")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.replot_trace is not None:
        with open(args.replot_trace) as f:
            trace_rows = list(csv.DictReader(f))
        png_path = args.replot_trace.with_suffix(".png")
        render_chart(
            trace_rows,
            png_path,
            title=f"Speculative Decoding Over Context — {args.label} (xellm)",
            subtitle=(
                f"Bold: cumulative avg tok/s · Faint: 64-tok round-normalized rolling tok/s "
                f"({args.max_tokens} tok, temp=0, commit {commit})"
            ),
            max_tokens=args.max_tokens,
        )
        print(f"Replotted PNG: {png_path}")
        return 0

    summary_rows: list[dict] = []
    trace_rows: list[dict] = []
    for mode_name, flags in MODES:
        s_rows, t_rows = run_mode(
            args.xellm,
            args.model,
            mode_name,
            flags,
            args.max_tokens,
            args.port,
            args.extra_arg,
        )
        summary_rows.extend(s_rows)
        trace_rows.extend(t_rows)

    summary_csv = args.out_dir / f"{ts}_spec_tasks_{slug}_{commit}.csv"
    trace_csv = args.out_dir / f"{ts}_spec_tasks_trace_{slug}_{commit}.csv"
    png_path = args.out_dir / f"{ts}_spec_tasks_{slug}_{commit}.png"

    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "task", "tokens", "elapsed_s", "tg_tps"])
        w.writeheader()
        w.writerows(summary_rows)

    with open(trace_csv, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["mode", "task", "gen_tok", "dt_ms", "dt_eff_ms", "rolling_tps", "avg_tps", "phase"],
        )
        w.writeheader()
        w.writerows(trace_rows)

    render_chart(
        trace_rows,
        png_path,
        title=f"Speculative Decoding Over Context — {args.label} (xellm)",
        subtitle=(
            f"Bold: cumulative avg tok/s · Faint: 64-tok round-normalized rolling tok/s "
            f"({args.max_tokens} tok, temp=0, commit {commit})"
        ),
        max_tokens=args.max_tokens,
    )
    print(f"\nSaved summary CSV: {summary_csv}")
    print(f"Saved trace CSV:   {trace_csv}")
    print(f"Saved PNG:         {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
