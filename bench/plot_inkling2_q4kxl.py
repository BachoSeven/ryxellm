#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=5.4.0",
#     "rich>=13.7.0",
#     "vl-convert-python>=1.7.0",
# ]
# ///
"""Regenerate Inkling-2-Mini-UD-Q4_K_XL comparison plots using tools/bench_compare.py."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import bench_compare as bc  # noqa: E402

BENCH_DIR = REPO_ROOT / "docs" / "bench"
BRAIN_DIR = Path("/home/aziis98/.gemini/antigravity-cli/brain/79ae69de-e409-4f66-9f09-8754b1eb5425")

MODEL_LABEL = "Inkling-2-Mini-UD-Q4_K_XL"
TG_TOKENS = 256

PP_CSVS = [
    BENCH_DIR / "20261201_2250_pp_lfmolith_b5aa44e.csv",
    BENCH_DIR / "20261201_2306_pp_llama-vulkan_441d0459.csv",
    BENCH_DIR / "20261201_2311_pp_llama-sycl_441d0459.csv",
]

TG_TRACE_CSVS = [
    BENCH_DIR / "20261201_2250_tg256_lfmolith_b5aa44e.csv",
    BENCH_DIR / "20261201_2315_tg256_llama-vulkan_441d0459.csv",
    BENCH_DIR / "20261201_2316_tg256_llama-sycl_441d0459.csv",
]

TG_SUMMARY_CSVS = [
    BENCH_DIR / "20261201_2250_tg256_summary_lfmolith_b5aa44e.csv",
    BENCH_DIR / "20261201_2315_tg256_summary_llama-vulkan_441d0459.csv",
    BENCH_DIR / "20261201_2316_tg256_summary_llama-sycl_441d0459.csv",
]

TG_DSPARK_TRACE_CSVS = [
    BENCH_DIR / "20261202_0024_tg256_lfmolith-dspark_3923bc7.csv",
    BENCH_DIR / "20261201_2250_tg256_lfmolith_b5aa44e.csv",
    BENCH_DIR / "20261202_0058_tg256_llama-vulkan-dspark_441d0459.csv",
    BENCH_DIR / "20261201_2315_tg256_llama-vulkan_441d0459.csv",
    BENCH_DIR / "20261202_0101_tg256_llama-sycl-dspark_441d0459.csv",
    BENCH_DIR / "20261201_2316_tg256_llama-sycl_441d0459.csv",
]

TG_DSPARK_SUMMARY_CSVS = [
    BENCH_DIR / "20261202_0024_tg256_summary_lfmolith-dspark_3923bc7.csv",
    BENCH_DIR / "20261201_2250_tg256_summary_lfmolith_b5aa44e.csv",
    BENCH_DIR / "20261202_0058_tg256_summary_llama-vulkan-dspark_441d0459.csv",
    BENCH_DIR / "20261201_2315_tg256_summary_llama-vulkan_441d0459.csv",
    BENCH_DIR / "20261202_0101_tg256_summary_llama-sycl-dspark_441d0459.csv",
    BENCH_DIR / "20261201_2316_tg256_summary_llama-sycl_441d0459.csv",
]


def main() -> int:
    pp_rows = bc.read_pp_csvs(PP_CSVS)
    tg_rows = bc.read_tg_trace_csvs(TG_TRACE_CSVS)
    tg_summaries = bc.read_tg_summary_csvs(TG_SUMMARY_CSVS)
    tg_dspark_rows = bc.read_tg_trace_csvs(TG_DSPARK_TRACE_CSVS)
    tg_dspark_summaries = bc.read_tg_summary_csvs(TG_DSPARK_SUMMARY_CSVS)

    pp_out = BENCH_DIR / "inkling2_mini_q4kxl_compare_pp.png"
    tg_out = BENCH_DIR / "inkling2_mini_q4kxl_compare_tg.png"
    tg_dspark_out = BENCH_DIR / "inkling2_mini_q4kxl_compare_tg_dspark.png"

    pp_chart = bc.build_pp_chart(pp_rows)
    bc.render_chart(pp_chart, pp_out)

    tg_chart = bc.build_tg_per_model_chart(
        MODEL_LABEL,
        tg_rows,
        TG_TOKENS,
        tg_summaries=tg_summaries,
    )
    bc.render_chart(tg_chart, tg_out)

    tg_dspark_chart = bc.build_tg_per_model_chart(
        MODEL_LABEL,
        tg_dspark_rows,
        TG_TOKENS,
        tg_summaries=tg_dspark_summaries,
    )
    bc.render_chart(tg_dspark_chart, tg_dspark_out)

    if BRAIN_DIR.is_dir():
        for src in (pp_out, tg_out, tg_dspark_out):
            dst = BRAIN_DIR / src.name
            shutil.copy2(src, dst)
            print(f"Copied {src} -> {dst}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
