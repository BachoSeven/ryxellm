#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=5.4.0",
#     "vl-convert-python>=1.7.0",
# ]
# ///
"""Generate publication-quality comparison plots for Inkling-2-Mini-UD-Q4_K_XL."""

from __future__ import annotations

from pathlib import Path
import altair as alt

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [
    REPO_ROOT / "docs" / "bench",
    Path("/home/aziis98/.gemini/antigravity-cli/brain/79ae69de-e409-4f66-9f09-8754b1eb5425"),
]

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"
FONT_MONO = "Iosevka, ui-monospace, SFMono-Regular, Menlo, monospace"

SUBTITLE_PP = "Inkling-2-Mini-UD-Q4_K_XL  ·  -t 8, --temp 0  ·  Intel Arc 140T (ARL UMA)"
SUBTITLE_TG = (
    "Inkling-2-Mini-UD-Q4_K_XL  ·  -t 8, --temp 0  ·  Intel Arc 140T (ARL UMA)  ·  "
    "MoE (128E top-8) verify bandwidth tradeoff"
)


def _minimal_config(
    chart: alt.TopLevelMixin,
    padding: dict[str, int] | None = None,
) -> alt.TopLevelMixin:
    return chart.configure(
        background="#ffffff",
        padding=padding or {"top": 14, "left": 14, "right": 18, "bottom": 12},
        font=FONT_SANS,
        title=alt.TitleConfig(
            font=FONT_SANS,
            fontSize=15,
            fontWeight=600,
            color="#111827",
            anchor="start",
            offset=12,
            subtitleFont=FONT_SANS,
            subtitleFontSize=11,
            subtitleFontWeight=400,
            subtitleColor="#6b7280",
            subtitlePadding=4,
        ),
        axis=alt.AxisConfig(
            labelFont=FONT_MONO,
            labelFontSize=10.5,
            labelColor="#4b5563",
            titleFont=FONT_SANS,
            titleFontSize=11,
            titleFontWeight=500,
            titleColor="#374151",
            titlePadding=8,
            domainColor="#d1d5db",
            domainWidth=0.8,
            tickColor="#d1d5db",
            tickSize=4,
            grid=True,
            gridColor="#f1f5f9",
            gridWidth=0.8,
        ),
        axisX=alt.AxisConfig(grid=False),
        header=alt.HeaderConfig(
            labelFont=FONT_SANS,
            labelFontSize=11.5,
            labelFontWeight=600,
            labelColor="#1f2937",
            titleFont=FONT_SANS,
            titleFontSize=11,
            titleColor="#6b7280",
        ),
        view=alt.ViewConfig(strokeWidth=0),
    )


def build_pp_chart() -> alt.TopLevelMixin:
    alt.data_transformers.disable_max_rows()

    series_order = [
        "lfmolith (--gpu)",
        "llama.cpp Vulkan (-ngl 99)",
        "llama.cpp SYCL (-ngl 99)",
    ]
    color_scale = alt.Scale(
        domain=series_order,
        range=["#2563eb", "#ea580c", "#0d9488"],
    )

    rows = [
        {"series": "lfmolith (--gpu)", "pp_size": "128", "tps": 36.05, "val_dy": -13},
        {"series": "lfmolith (--gpu)", "pp_size": "512", "tps": 69.63, "val_dy": -13},
        {"series": "lfmolith (--gpu)", "pp_size": "1024", "tps": 69.37, "val_dy": -13},
        {"series": "llama.cpp Vulkan (-ngl 99)", "pp_size": "128", "tps": 33.30, "val_dy": 14},
        {"series": "llama.cpp Vulkan (-ngl 99)", "pp_size": "512", "tps": 63.10, "val_dy": 14},
        {"series": "llama.cpp Vulkan (-ngl 99)", "pp_size": "1024", "tps": 63.54, "val_dy": 14},
        {"series": "llama.cpp SYCL (-ngl 99)", "pp_size": "128", "tps": 20.45, "val_dy": 14},
        {"series": "llama.cpp SYCL (-ngl 99)", "pp_size": "512", "tps": 22.74, "val_dy": 14},
        {"series": "llama.cpp SYCL (-ngl 99)", "pp_size": "1024", "tps": 22.73, "val_dy": 14},
    ]
    for r in rows:
        r["val_label"] = f"{r['tps']:.2f}"

    pp_order = ["128", "512", "1024"]
    y_domain = [0.0, 84.0]
    src = alt.InlineData(values=rows)

    lines = (
        alt.Chart(src)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X(
                "pp_size:O",
                sort=pp_order,
                title="Prompt Size (tokens)",
                axis=alt.Axis(labelAngle=0),
                scale=alt.Scale(paddingInner=0.5, paddingOuter=0.25),
            ),
            y=alt.Y(
                "tps:Q",
                title="Prefill (pp tok/s)",
                scale=alt.Scale(domain=y_domain),
            ),
            color=alt.Color("series:N", scale=color_scale, legend=None),
        )
    )

    pts = (
        alt.Chart(src)
        .mark_circle(size=52, opacity=0.98)
        .encode(
            x=alt.X("pp_size:O", sort=pp_order),
            y=alt.Y("tps:Q", scale=alt.Scale(domain=y_domain)),
            color=alt.Color("series:N", scale=color_scale, legend=None),
        )
    )

    # Value labels above/below points with white halo
    val_layers = []
    for dy_val in (-13, 14):
        sub_rows = [r for r in rows if r["val_dy"] == dy_val]
        sub_src = alt.InlineData(values=sub_rows)
        val_layers.append(
            alt.Chart(sub_src)
            .mark_text(
                align="center",
                baseline="middle",
                dy=dy_val,
                font=FONT_MONO,
                fontSize=9.5,
                fontWeight=600,
                color="#ffffff",
                stroke="#ffffff",
                strokeWidth=3.5,
                strokeJoin="round",
            )
            .encode(x=alt.X("pp_size:O", sort=pp_order), y=alt.Y("tps:Q"), text="val_label:N")
        )
        val_layers.append(
            alt.Chart(sub_src)
            .mark_text(
                align="center",
                baseline="middle",
                dy=dy_val,
                font=FONT_MONO,
                fontSize=9.5,
                fontWeight=600,
            )
            .encode(
                x=alt.X("pp_size:O", sort=pp_order),
                y=alt.Y("tps:Q"),
                text="val_label:N",
                color=alt.Color("series:N", scale=color_scale, legend=None),
            )
        )

    # Direct series labels to the right of pp1024
    end_labels = [
        {"pp_size": "1024", "tps": 69.37, "series": "lfmolith (--gpu)"},
        {"pp_size": "1024", "tps": 63.54, "series": "llama.cpp Vulkan (-ngl 99)"},
        {"pp_size": "1024", "tps": 22.73, "series": "llama.cpp SYCL (-ngl 99)"},
    ]
    end_src = alt.InlineData(values=end_labels)
    end_halo = (
        alt.Chart(end_src)
        .mark_text(
            align="left",
            baseline="middle",
            dx=10,
            font=FONT_SANS,
            fontSize=10.0,
            fontWeight=600,
            color="#ffffff",
            stroke="#ffffff",
            strokeWidth=4,
            strokeJoin="round",
        )
        .encode(x=alt.X("pp_size:O", sort=pp_order), y=alt.Y("tps:Q"), text="series:N")
    )
    end_fg = (
        alt.Chart(end_src)
        .mark_text(
            align="left",
            baseline="middle",
            dx=10,
            font=FONT_SANS,
            fontSize=10.0,
            fontWeight=600,
        )
        .encode(
            x=alt.X("pp_size:O", sort=pp_order),
            y=alt.Y("tps:Q"),
            text="series:N",
            color=alt.Color("series:N", scale=color_scale, legend=None),
        )
    )

    chart = (
        alt.layer(lines, pts, *val_layers, end_halo, end_fg)
        .properties(
            width=360,
            height=220,
            title=alt.TitleParams(
                text="Prompt Processing (pp) — lfmolith vs llama.cpp",
                subtitle=SUBTITLE_PP,
            ),
        )
    )
    return _minimal_config(
        chart,
        padding={"top": 14, "left": 14, "right": 155, "bottom": 12},
    )


def build_tg_chart() -> alt.TopLevelMixin:
    alt.data_transformers.disable_max_rows()

    panels_spec = [
        {
            "engine": "lfmolith",
            "width": 275,
            "bars": [
                {
                    "variant": "--no-gpu",
                    "tps": 8.80,
                    "val": "8.80",
                    "sub": "DSpark OFF",
                    "color": "#60a5fa",
                },
                {
                    "variant": "--gpu",
                    "tps": 8.46,
                    "val": "8.46",
                    "sub": "DSpark OFF",
                    "color": "#2563eb",
                },
                {
                    "variant": "--gpu K=2",
                    "tps": 5.85,
                    "val": "5.85",
                    "sub": "42.0% acc",
                    "color": "#7c3aed",
                },
                {
                    "variant": "--gpu K=3",
                    "tps": 4.84,
                    "val": "4.84",
                    "sub": "32.3% acc",
                    "color": "#a855f7",
                },
            ],
        },
        {
            "engine": "llama.cpp Vulkan (-ngl 99)",
            "width": 135,
            "bars": [
                {
                    "variant": "OFF",
                    "tps": 7.80,
                    "val": "7.8",
                    "sub": "DSpark OFF",
                    "color": "#ea580c",
                },
                {
                    "variant": "ON (K=3)",
                    "tps": 6.60,
                    "val": "6.6",
                    "sub": "45.6% acc",
                    "color": "#dc2626",
                },
            ],
        },
        {
            "engine": "llama.cpp SYCL (-ngl 99)",
            "width": 135,
            "bars": [
                {
                    "variant": "OFF",
                    "tps": 1.20,
                    "val": "1.2",
                    "sub": "DSpark OFF",
                    "color": "#0d9488",
                },
                {
                    "variant": "ON",
                    "tps": 0.70,
                    "val": "0.7",
                    "sub": "DSpark ON",
                    "color": "#059669",
                },
            ],
        },
    ]

    y_domain = [0.0, 10.6]
    panel_charts: list[alt.TopLevelMixin] = []

    for idx, spec in enumerate(panels_spec):
        bars = spec["bars"]
        order = [b["variant"] for b in bars]
        color_scale = alt.Scale(
            domain=order,
            range=[b["color"] for b in bars],
        )
        src = alt.InlineData(values=bars)
        show_y = idx == 0
        y_axis = alt.Axis() if show_y else alt.Axis(labels=False, ticks=False, domain=False)
        y_title = "Decode (tg128 tok/s)" if show_y else None

        bar_layer = (
            alt.Chart(src)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, width=34)
            .encode(
                x=alt.X(
                    "variant:N",
                    sort=order,
                    title=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelFont=FONT_SANS,
                        labelFontSize=9.5,
                        labelColor="#374151",
                        labelLineHeight=12,
                    ),
                ),
                y=alt.Y("tps:Q", title=y_title, axis=y_axis, scale=alt.Scale(domain=y_domain)),
                color=alt.Color("variant:N", scale=color_scale, legend=None),
            )
        )

        # Primary value label (tok/s)
        val_layer = (
            alt.Chart(src)
            .mark_text(
                align="center",
                baseline="bottom",
                dy=-14,
                font=FONT_MONO,
                fontSize=10.5,
                fontWeight=700,
                color="#111827",
            )
            .encode(
                x=alt.X("variant:N", sort=order),
                y=alt.Y("tps:Q"),
                text="val:N",
            )
        )

        # Secondary annotation (DSpark OFF/ON or acceptance %)
        sub_layer = (
            alt.Chart(src)
            .mark_text(
                align="center",
                baseline="bottom",
                dy=-3,
                font=FONT_MONO,
                fontSize=8.5,
                fontWeight=500,
                color="#6b7280",
            )
            .encode(
                x=alt.X("variant:N", sort=order),
                y=alt.Y("tps:Q"),
                text="sub:N",
            )
        )

        panel = alt.layer(bar_layer, val_layer, sub_layer).properties(
            width=spec["width"],
            height=220,
            title=alt.TitleParams(
                text=spec["engine"],
                fontSize=12.0,
                fontWeight=600,
                color="#1f2937",
                anchor="middle",
                offset=8,
            ),
        )
        panel_charts.append(panel)

    combined = (
        alt.hconcat(*panel_charts, spacing=20)
        .resolve_scale(color="independent")
        .properties(
            title=alt.TitleParams(
                text="Token Generation (tg128) — DSpark OFF vs DSpark ON",
                subtitle=SUBTITLE_TG,
            )
        )
    )
    return _minimal_config(combined)


def render(chart: alt.TopLevelMixin, filename: str) -> list[Path]:
    written: list[Path] = []
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        chart.save(str(out_path), scale_factor=2)
        print(f"Wrote {out_path}")
        written.append(out_path)
    return written


def main() -> int:
    render(build_pp_chart(), "inkling2_mini_q4kxl_compare_pp.png")
    render(build_tg_chart(), "inkling2_mini_q4kxl_compare_tg.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
