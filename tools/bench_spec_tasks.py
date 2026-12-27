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
compares Standard vs n-gram vs DSpark vs n-gram + DSpark across 1,024-token tasks.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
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


def run_mode(
    xellm_bin: str,
    model_spec: str,
    mode_name: str,
    flags: list[str],
    max_tokens: int,
    port: int,
    extra_args: list[str],
) -> list[dict]:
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
    rows: list[dict] = []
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

        # Short warm-up request (8 tokens) so GPU kernels/caches are warm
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
            n_tok = 0
            t_first = None
            t_last = None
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
                    t_last = now
                    n_tok += 1
            elapsed = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 1.0
            tg_tps = (n_tok - 1) / elapsed if n_tok > 1 else 0.0
            print(
                f"[{mode_name:15s}] {task_name:22s}: {tg_tps:6.2f} tok/s ({n_tok} tok in {elapsed:.2f}s)",
                flush=True,
            )
            rows.append({
                "mode": mode_name,
                "task": task_name,
                "tokens": n_tok,
                "elapsed_s": round(elapsed, 3),
                "tg_tps": round(tg_tps, 2),
            })
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=5)
    return rows


def render_chart(rows: list[dict], out_png: Path, title: str, subtitle: str) -> None:
    task_order = [t[0] for t in TASKS]
    mode_order = [m[0] for m in MODES]

    std_by_task = {r["task"]: r["tg_tps"] for r in rows if r["mode"] == "Standard"}
    plot_rows = []
    for r in rows:
        base = std_by_task.get(r["task"], 0.0)
        ratio = r["tg_tps"] / base if base > 0 else 1.0
        lbl = f"{r['tg_tps']:.1f}" if r["mode"] == "Standard" else f"{r['tg_tps']:.1f} ({ratio:.2f}×)"
        plot_rows.append({**r, "label": lbl})

    max_tps = max(r["tg_tps"] for r in plot_rows) if plot_rows else 100.0
    x_max = max(120.0, ((int(max_tps) // 25) + 2) * 25.0)

    color_scale = alt.Scale(
        domain=mode_order,
        range=[MODE_COLORS[m] for m in mode_order],
    )

    base = alt.Chart(alt.Data(values=plot_rows)).encode(
        y=alt.Y(
            "mode:N",
            sort=mode_order,
            title=None,
            axis=alt.Axis(labelFont=FONT_SANS, labelFontSize=11, labelColor="#334155", ticks=False),
        ),
        x=alt.X(
            "tg_tps:Q",
            title="Decode Throughput (tok/s, ~1,024 tokens, temp=0)",
            scale=alt.Scale(domain=[0, x_max]),
            axis=alt.Axis(
                labelFont=FONT_MONO,
                labelFontSize=11,
                titleFont=FONT_SANS,
                titleFontSize=11,
                titleColor="#334155",
                gridColor="#e2e8f0",
            ),
        ),
    )

    bars = base.mark_bar(cornerRadiusEnd=3, height=18).encode(
        color=alt.Color("mode:N", scale=color_scale, legend=None),
    )

    labels = base.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        font=FONT_MONO,
        fontSize=11,
        fontWeight="bold",
        color="#0f172a",
    ).encode(text="label:N")

    chart = (
        (bars + labels)
        .properties(width=620, height=100)
        .facet(
            row=alt.Row(
                "task:N",
                sort=task_order,
                title=None,
                header=alt.Header(
                    labelOrient="top",
                    labelAnchor="start",
                    labelFont=FONT_SANS,
                    labelFontSize=12,
                    labelFontWeight="bold",
                    labelColor="#0f172a",
                    labelPadding=4,
                ),
            ),
            spacing=14,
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

    chart.save(str(out_png), scale_factor=2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xellm", default=str(REPO_ROOT / "bin" / "xellm"))
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B-GGUF:QAD-Q4_0")
    ap.add_argument("--label", default="LFM3-1.7B Q4_0")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--port", type=int, default=19933)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--extra-arg", action="append", default=[])
    args = ap.parse_args()

    commit = git_short_rev()
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    slug = args.label.replace(" ", "_")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for mode_name, flags in MODES:
        all_rows.extend(
            run_mode(
                args.xellm,
                args.model,
                mode_name,
                flags,
                args.max_tokens,
                args.port,
                args.extra_arg,
            )
        )

    csv_path = args.out_dir / f"{ts}_spec_tasks_{slug}_{commit}.csv"
    png_path = args.out_dir / f"{ts}_spec_tasks_{slug}_{commit}.png"

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "task", "tokens", "elapsed_s", "tg_tps"])
        w.writeheader()
        w.writerows(all_rows)

    render_chart(
        all_rows,
        png_path,
        title=f"Speculative Decoding by Task — {args.label} (xellm)",
        subtitle=f"Standard vs n-gram vs DSpark vs n-gram + DSpark ({args.max_tokens} tok, temp=0, commit {commit})",
    )
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved PNG: {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
