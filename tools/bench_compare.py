#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=5.4.0",
#     "rich>=13.7.0",
#     "vl-convert-python>=1.7.0",
# ]
# ///
"""
Benchmark lfmolith against llama.cpp (Vulkan & SYCL) across supported GGUF models.

Runs strictly sequentially (one backend + one model at a time):
  1. Prefill (pp) throughput grid across pp sizes (e.g. 128..1024) and KV depths
     (e.g. 0..1024) via `lfmolith bench` and `llama-bench -o json`.
  2. Continuous token generation (tg) decode trace up to ~4K context tokens via
     spawned `lfmolith serve` and `llama-server` HTTP SSE streaming + timings.

Stores per-backend CSV files suffixed with each codebase's git commit hash in
`<repo>/docs/bench/` by default and renders minimal Altair PNG comparison plots
using Inter (sans-serif) and Iosevka (monospace).
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import logging
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import altair as alt
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "bench"

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"
FONT_MONO = "Iosevka, ui-monospace, SFMono-Regular, Menlo, monospace"

BACKEND_ORDER = (
    "lfmolith-dspark",
    "lfmolith-mtp",
    "lfmolith",
    "llama-vulkan-dspark",
    "llama-vulkan-mtp",
    "llama-vulkan",
    "llama-sycl-dspark",
    "llama-sycl-mtp",
    "llama-sycl",
)
BACKEND_LABELS = {
    "lfmolith-dspark": "lfmolith (DSpark)",
    "lfmolith-mtp": "lfmolith (MTP)",
    "lfmolith": "lfmolith",
    "llama-vulkan-dspark": "llama.cpp (Vulkan, DSpark)",
    "llama-vulkan-mtp": "llama.cpp (Vulkan, MTP)",
    "llama-vulkan": "llama.cpp (Vulkan)",
    "llama-sycl-dspark": "llama.cpp (SYCL, DSpark)",
    "llama-sycl-mtp": "llama.cpp (SYCL, MTP)",
    "llama-sycl": "llama.cpp (SYCL)",
}
BACKEND_COLORS = {
    "lfmolith-dspark": "#7c3aed",
    "lfmolith-mtp": "#7c3aed",
    "lfmolith": "#2563eb",
    "llama-vulkan-dspark": "#dc2626",
    "llama-vulkan-mtp": "#dc2626",
    "llama-vulkan": "#ea580c",
    "llama-sycl-dspark": "#059669",
    "llama-sycl-mtp": "#059669",
    "llama-sycl": "#0d9488",
}

DEFAULT_TG_PROMPT = (
    "Write a thorough, highly detailed technical monograph analyzing deterministic "
    "systems programming in C and modern hardware performance. Cover memory layouts, "
    "cache-line alignment, SIMD vectorization (AVX2, AVX-VNNI), matrix tiling, "
    "ring buffers, lock-free queues, allocator design, profiling methodology, and "
    "120 numbered engineering principles with concrete numerical examples, worked "
    "formulas, and trade-offs for every single item. Do not summarize, skip, or "
    "abbreviate any item."
)
CONTINUE_TG_PROMPT = (
    "Continue seamlessly from where you stopped with the remaining numbered items "
    "and worked calculations, maintaining full technical depth without repeating "
    "or summarizing."
)

CONSOLE = Console(stderr=True, soft_wrap=True)
LOG = logging.getLogger("bench_compare")


class _NoWrapRichHandler(logging.Handler):
    """Emit timestamped log lines via Rich Console without soft-wrapping lines."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ts = time.strftime("%H:%M:%S", time.localtime(record.created))
            lvl = record.levelname
            msg = record.getMessage()
            if record.exc_info:
                msg = f"{msg}\n{self.formatException(record.exc_info)}"
            prefix = f"[{ts}] {lvl:<5s}"
            CONSOLE.print(
                f"{prefix} {msg}",
                soft_wrap=True,
                markup=False,
                highlight=False,
                crop=False,
            )
        except Exception:
            self.handleError(record)


@dataclass(frozen=True)
class ModelSpec:
    label: str
    path: Path
    filename: str
    resolved_filename: str


@dataclass(frozen=True)
class BackendSpec:
    key: str
    display_name: str
    bench_bin: Path
    server_bin: Path | None
    commit: str
    env: dict[str, str]
    extra_args: tuple[str, ...]


@dataclass(frozen=True)
class PpRow:
    backend: str
    commit: str
    model: str
    model_file: str
    pp_size: int
    depth: int
    reps: int
    tps_median: float
    tps_std: float


@dataclass(frozen=True)
class TgTraceRow:
    backend: str
    commit: str
    model: str
    model_file: str
    turn: int
    gen_tok: int
    ctx_pos: int
    dt_ms: float
    tps: float
    rolling_tps: float
    avg_tps: float
    phase: str


@dataclass(frozen=True)
class TgSummaryRow:
    backend: str
    commit: str
    model: str
    model_file: str
    prompt_tokens: int
    gen_tokens: int
    pp_tps: float
    tg_tps: float
    wall_s: float
    tg_target: int = 0
    ctx_size: int = 0
    think: bool = True


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        handlers=[_NoWrapRichHandler()],
        force=True,
    )


def parse_int_list(raw: str, name: str) -> list[int]:
    vals: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        try:
            vals.append(int(s))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid integer '{s}' in {name}") from exc
    if not vals:
        raise argparse.ArgumentTypeError(f"{name} must contain at least one integer")
    return vals


def infer_model_label(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"-it-qat-", " QAT ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"-qat-", " QAT ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"-QAD-", " ", stem, flags=re.IGNORECASE)
    stem = stem.replace("-UD-", " UD-")
    return re.sub(r"\s+", " ", stem).strip()


def parse_model_spec(raw: str) -> ModelSpec:
    if "=" in raw and not Path(raw).exists():
        label, path_str = raw.split("=", 1)
        p = Path(os.path.abspath(os.path.expanduser(path_str)))
        lbl = label.strip() or infer_model_label(p)
    else:
        p = Path(os.path.abspath(os.path.expanduser(raw)))
        lbl = infer_model_label(p)
    resolved_name = p.resolve().name if p.exists() else p.name
    return ModelSpec(label=lbl, path=p, filename=p.name, resolved_filename=resolved_name)


def resolve_executable(candidate: Path, names: tuple[str, ...]) -> Path | None:
    p = candidate.expanduser().resolve()
    if p.is_file() and os.access(p, os.X_OK):
        if p.name in names:
            return p
        for name in names:
            sibling = p.parent / name
            if sibling.is_file() and os.access(sibling, os.X_OK):
                return sibling
        return p

    search_dirs = [p, p / "bin", p / "build" / "bin"]
    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in names:
            exe = d / name
            if exe.is_file() and os.access(exe, os.X_OK):
                return exe
    return None


def find_git_commit(start_path: Path) -> str | None:
    cur = start_path.resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        if (parent / ".git").exists():
            try:
                res = subprocess.run(
                    ["git", "-C", str(parent), "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rev = res.stdout.strip()
                if rev:
                    return rev
            except (OSError, subprocess.CalledProcessError):
                return None
    return None


def find_git_commit_timestamp(commit: str | None) -> str:
    """Return YYYYMMDD_HHMM for the given commit in REPO_ROOT, or current local time."""
    if commit and commit != "unknown":
        try:
            res = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "show", "-s", "--format=%cd", "--date=format:%Y%m%d_%H%M", commit],
                capture_output=True,
                text=True,
                check=True,
            )
            ts = res.stdout.strip()
            if re.fullmatch(r"\d{8}_\d{4}", ts):
                return ts
        except (OSError, subprocess.CalledProcessError):
            pass
    return datetime.now().strftime("%Y%m%d_%H%M")


def probe_llama_version_commit(exe: Path, env: dict[str, str]) -> str:
    try:
        res = subprocess.run(
            [str(exe), "--version"],
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
        )
        txt = (res.stdout + "\n" + res.stderr).strip()
        m = re.search(r"version:\s*\d+\s*\(([0-9a-fA-F]{7,12})\)", txt)
        if m:
            return m.group(1)[:8]
        m2 = re.search(r"\b([0-9a-fA-F]{7,10})\b", txt)
        if m2:
            return m2.group(1)[:8]
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def load_oneapi_env(setvars_path: Path, base_env: dict[str, str]) -> dict[str, str]:
    if not setvars_path.is_file():
        LOG.warning("oneAPI setvars not found at %s; running SYCL without sourcing it", setvars_path)
        return dict(base_env)
    LOG.info("Sourcing Intel oneAPI environment from %s", setvars_path)
    cmd = ["bash", "-c", 'set +u; source "$1" --force >/dev/null 2>&1; env -0', "_", str(setvars_path)]
    try:
        res = subprocess.run(cmd, capture_output=True, env=base_env, timeout=30, check=True)
        out_env: dict[str, str] = {}
        for item in res.stdout.split(b"\0"):
            if not item or b"=" not in item:
                continue
            k, v = item.split(b"=", 1)
            out_env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
        return out_env
    except (OSError, subprocess.SubprocessError) as exc:
        LOG.warning("Failed to source %s (%s); continuing with current environment", setvars_path, exc)
        return dict(base_env)


def build_backend_env(base_env: dict[str, str], bin_dir: Path) -> dict[str, str]:
    env = dict(base_env)
    ld_old = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{ld_old}" if ld_old else str(bin_dir)
    return env


def resolve_backends(args: argparse.Namespace) -> list[BackendSpec]:
    backends: list[BackendSpec] = []
    base_env = dict(os.environ)
    llama_env: dict[str, str] | None = None

    if args.lfmolith is not None:
        lfm_bin = Path(args.lfmolith).expanduser().resolve()
        if not (lfm_bin.is_file() and os.access(lfm_bin, os.X_OK)):
            raise SystemExit(f"error: lfmolith binary not executable: {lfm_bin}")
        commit = find_git_commit(lfm_bin) or find_git_commit(REPO_ROOT) or "unknown"
        if getattr(args, "lfmolith_dspark", False):
            backends.append(
                BackendSpec(
                    key="lfmolith-dspark",
                    display_name=BACKEND_LABELS["lfmolith-dspark"],
                    bench_bin=lfm_bin,
                    server_bin=lfm_bin,
                    commit=commit,
                    env=dict(base_env),
                    extra_args=tuple(args.lfmolith_arg),
                )
            )
        if args.lfmolith_mtp:
            backends.append(
                BackendSpec(
                    key="lfmolith-mtp",
                    display_name=BACKEND_LABELS["lfmolith-mtp"],
                    bench_bin=lfm_bin,
                    server_bin=lfm_bin,
                    commit=commit,
                    env=dict(base_env),
                    extra_args=tuple(args.lfmolith_arg),
                )
            )
        if getattr(args, "enable_lfmolith", True):
            backends.append(
                BackendSpec(
                    key="lfmolith",
                    display_name=BACKEND_LABELS["lfmolith"],
                    bench_bin=lfm_bin,
                    server_bin=lfm_bin,
                    commit=commit,
                    env=dict(base_env),
                    extra_args=tuple(args.lfmolith_arg),
                )
            )

    for key, raw_path, extra in (
        ("llama-vulkan", args.vulkan, args.vulkan_arg),
        ("llama-sycl", args.sycl, args.sycl_arg),
    ):
        if raw_path is None:
            continue
        p = Path(raw_path).expanduser().resolve()
        bench_bin = resolve_executable(p, ("llama-bench",))
        if bench_bin is None:
            raise SystemExit(f"error: could not locate llama-bench under {p} for {key}")
        server_bin = resolve_executable(p, ("llama-server",))
        if server_bin is None and args.tg_tokens > 0:
            raise SystemExit(f"error: could not locate llama-server under {p} for {key} (--tg-tokens > 0)")

        if llama_env is None:
            # Both build-vulkan and build-sycl-full link against Intel oneAPI MKL shared libs.
            llama_env = load_oneapi_env(args.oneapi_setvars, base_env)
        env = build_backend_env(llama_env, bench_bin.parent)
        commit = find_git_commit(bench_bin) or find_git_commit(p) or probe_llama_version_commit(bench_bin, env)
        if getattr(args, "llama_dspark", False):
            dspark_key = f"{key}-dspark"
            backends.append(
                BackendSpec(
                    key=dspark_key,
                    display_name=BACKEND_LABELS[dspark_key],
                    bench_bin=bench_bin,
                    server_bin=server_bin,
                    commit=commit,
                    env=dict(env),
                    extra_args=tuple(extra),
                )
            )
        if args.llama_mtp:
            mtp_key = f"{key}-mtp"
            backends.append(
                BackendSpec(
                    key=mtp_key,
                    display_name=BACKEND_LABELS[mtp_key],
                    bench_bin=bench_bin,
                    server_bin=server_bin,
                    commit=commit,
                    env=dict(env),
                    extra_args=tuple(extra),
                )
            )
        if getattr(args, "enable_llama_base", True):
            backends.append(
                BackendSpec(
                    key=key,
                    display_name=BACKEND_LABELS[key],
                    bench_bin=bench_bin,
                    server_bin=server_bin,
                    commit=commit,
                    env=env,
                    extra_args=tuple(extra),
                )
            )

    if not backends:
        raise SystemExit("error: enable at least one backend (--lfmolith, --vulkan, or --sycl)")
    return backends


_LFM_BENCH_RE = re.compile(
    r"depth\s+(?P<depth>\d+):\s+pp(?P<pp>\d+)\s+(?P<pp_tps>[0-9]+(?:\.[0-9]+)?)\s+tok/s"
    r"\s+tg(?P<tg>\d+)\s+(?P<tg_tps>[0-9]+(?:\.[0-9]+)?)\s+tok/s"
)


def parse_lfmolith_bench_line(line: str) -> tuple[int, int, float, int, float] | None:
    m = _LFM_BENCH_RE.search(line)
    if not m:
        return None
    return (
        int(m.group("depth")),
        int(m.group("pp")),
        float(m.group("pp_tps")),
        int(m.group("tg")),
        float(m.group("tg_tps")),
    )


def _extract_llama_bench_payload(raw_text: str) -> list[dict[str, object]]:
    decoder = json.JSONDecoder()
    candidates: list[list[dict[str, object]]] = []
    idx = 0
    n = len(raw_text)
    while idx < n:
        pos_arr = raw_text.find("[", idx)
        pos_obj = raw_text.find("{", idx)
        starts = [p for p in (pos_arr, pos_obj) if p >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            obj, end = decoder.raw_decode(raw_text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        items = [obj] if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
        dict_items = [x for x in items if isinstance(x, dict) and ("n_prompt" in x or "avg_ts" in x)]
        if dict_items:
            candidates.append(dict_items)
        idx = max(end, start + 1)
    if candidates:
        return candidates[-1]
    raise json.JSONDecodeError("no llama-bench JSON payload found", raw_text, 0)


def parse_llama_bench_json(raw_json: str, backend: BackendSpec, model: ModelSpec, default_depth: int) -> list[PpRow]:
    data = _extract_llama_bench_payload(raw_json)
    rows: list[PpRow] = []
    for entry in data:
        n_prompt = int(entry.get("n_prompt", 0))
        n_gen = int(entry.get("n_gen", 0))
        if n_prompt <= 0 or n_gen != 0:
            continue
        depth = int(entry.get("n_depth", entry.get("depth", default_depth)))
        samples = [float(x) for x in entry.get("samples_ts", []) if isinstance(x, (int, float))]
        tps_med = statistics.median(samples) if samples else float(entry.get("avg_ts", 0.0))
        tps_std = (
            statistics.stdev(samples)
            if len(samples) > 1
            else float(entry.get("stddev_ts", 0.0))
        )
        reps = len(samples) if samples else int(entry.get("n_reps", 1))
        rows.append(
            PpRow(
                backend=backend.key,
                commit=backend.commit,
                model=model.label,
                model_file=model.filename,
                pp_size=n_prompt,
                depth=depth,
                reps=reps,
                tps_median=round(tps_med, 3),
                tps_std=round(tps_std, 3),
            )
        )
    return rows


def run_pp_lfmolith(
    backend: BackendSpec,
    model: ModelSpec,
    missing_pairs: list[tuple[int, int]],
    reps: int,
    threads: int,
    out_dir: Path,
    progress: Progress,
    stage_task: TaskID,
    overall_task: TaskID,
) -> list[PpRow]:
    rows: list[PpRow] = []
    by_pp: dict[int, list[int]] = {}
    for pp_sz, d_v in missing_pairs:
        by_pp.setdefault(pp_sz, []).append(d_v)

    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model.label)
    log_path = out_dir / "logs" / f"pp_{backend.key}_{backend.commit}_{safe_model}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_f:
        for pp_sz, depth_list in by_pp.items():
            depth_arg = ",".join(str(d) for d in depth_list)
            cmd = [
                str(backend.bench_bin),
                "bench",
                str(model.path),
                "--pp",
                str(pp_sz),
                "--tg",
                "0",
                "--depth",
                depth_arg,
                "--reps",
                str(reps),
            ]
            if threads > 0:
                cmd.extend(["-t", str(threads)])
            cmd.extend(backend.extra_args)

            progress.update(stage_task, description=f"[cyan]{backend.key}[/cyan] pp={pp_sz} depths={depth_arg}")
            LOG.debug("Running: %s", " ".join(cmd))
            log_f.write(f"$ {' '.join(cmd)}\n")
            log_f.flush()
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=backend.env,
            )
            assert proc.stdout is not None
            collected: list[str] = []
            for line in proc.stdout:
                sline = line.rstrip()
                collected.append(sline)
                log_f.write(sline + "\n")
                LOG.debug("[%s] %s", backend.key, sline)
                parsed = parse_lfmolith_bench_line(line)
                if parsed is not None:
                    depth_v, pp_v, pp_tps, _, _ = parsed
                    rows.append(
                        PpRow(
                            backend=backend.key,
                            commit=backend.commit,
                            model=model.label,
                            model_file=model.filename,
                            pp_size=pp_v,
                            depth=depth_v,
                            reps=reps,
                            tps_median=round(pp_tps, 3),
                            tps_std=0.0,
                        )
                    )
                    LOG.info(
                        "  pp | %-12s | %-24s | d=%-4d pp=%-4d -> %.2f tok/s",
                        backend.key,
                        model.label,
                        depth_v,
                        pp_v,
                        pp_tps,
                    )
                    progress.advance(stage_task, 1)
                    progress.advance(overall_task, 1)

            log_f.flush()
            rc = proc.wait()
            if rc != 0:
                tail = "\n".join(collected[-20:])
                raise RuntimeError(f"lfmolith bench failed (rc={rc}):\n{tail}")
    return rows


def run_pp_llama_bench(
    backend: BackendSpec,
    model: ModelSpec,
    missing_pairs: list[tuple[int, int]],
    reps: int,
    threads: int,
    out_dir: Path,
    progress: Progress,
    stage_task: TaskID,
    overall_task: TaskID,
) -> list[PpRow]:
    rows: list[PpRow] = []
    by_depth: dict[int, list[int]] = {}
    for pp_sz, d_v in missing_pairs:
        by_depth.setdefault(d_v, []).append(pp_sz)

    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model.label)
    log_path = out_dir / "logs" / f"pp_{backend.key}_{backend.commit}_{safe_model}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_f:
        for depth_v, pp_list in by_depth.items():
            pp_arg = ",".join(str(p) for p in pp_list)
            cmd = [
                str(backend.bench_bin),
                "-m",
                str(model.path),
                "-p",
                pp_arg,
                "-n",
                "0",
                "-d",
                str(depth_v),
                "-r",
                str(reps),
                "-o",
                "json",
            ]
            if threads > 0:
                cmd.extend(["-t", str(threads)])
            cmd.extend(backend.extra_args)

            progress.update(stage_task, description=f"[cyan]{backend.key}[/cyan] llama-bench d={depth_v} pp={pp_arg}")
            LOG.debug("Running: %s", " ".join(cmd))
            log_f.write(f"$ {' '.join(cmd)}\n")
            res = subprocess.run(cmd, capture_output=True, text=True, env=backend.env)
            if res.stderr:
                log_f.write(res.stderr + "\n")
            if res.stdout:
                log_f.write(res.stdout + "\n")
            log_f.flush()
            if res.returncode != 0:
                raise RuntimeError(
                    f"{backend.key} llama-bench failed (rc={res.returncode}):\n{res.stderr.strip()}\n{res.stdout.strip()}"
                )
            parsed = parse_llama_bench_json(res.stdout, backend, model, default_depth=depth_v)
            for row in parsed:
                rows.append(row)
                LOG.info(
                    "  pp | %-12s | %-24s | d=%-4d pp=%-4d -> %.2f tok/s (std %.2f)",
                    backend.key,
                    model.label,
                    row.depth,
                    row.pp_size,
                    row.tps_median,
                    row.tps_std,
                )
            step_inc = len(parsed) if parsed else len(pp_list)
            progress.advance(stage_task, step_inc)
            progress.advance(overall_task, step_inc)
    return rows


def wait_for_server_health(
    host: str,
    port: int,
    proc: subprocess.Popen[str],
    log_path: Path,
    timeout_s: float = 180.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            if log_path.is_file():
                tail = "\n" + "\n".join(log_path.read_text("utf-8", "replace").splitlines()[-25:])
            raise RuntimeError(f"server exited early with code {proc.returncode}{tail}")
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", "replace")
            conn.close()
            if resp.status == 200:
                return
            last_err = f"HTTP {resp.status}: {body}"
        except OSError as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"timed out waiting for server /health on {host}:{port} ({last_err})")


def terminate_process(proc: subprocess.Popen[str], name: str) -> None:
    if proc.poll() is not None:
        return
    LOG.debug("Stopping %s (pid=%d)", name, proc.pid)
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        LOG.warning("%s did not exit on SIGTERM; sending SIGKILL", name)
        proc.kill()
        proc.wait(timeout=5)


def spawn_server(
    backend: BackendSpec,
    model: ModelSpec,
    host: str,
    port: int,
    ctx_size: int,
    threads: int,
    think: bool,
    log_path: Path,
) -> tuple[subprocess.Popen[str], object]:
    assert backend.server_bin is not None
    if backend.key in ("lfmolith", "lfmolith-mtp", "lfmolith-dspark"):
        cmd = [
            str(backend.server_bin),
            "serve",
            str(model.path),
            "--host",
            host,
            "--port",
            str(port),
            "--ctx",
            str(ctx_size),
            "--think" if think else "--no-think",
        ]
        if backend.key == "lfmolith-mtp":
            cmd.append("--mtp")
        elif backend.key == "lfmolith-dspark":
            cmd.append("--dspark")
        if threads > 0:
            cmd.extend(["-t", str(threads)])
    else:
        cmd = [
            str(backend.server_bin),
            "-m",
            str(model.path),
            "--host",
            host,
            "--port",
            str(port),
            "-c",
            str(ctx_size),
            "-np",
            "1",
            "-ngl",
            "99",
        ]
        if threads > 0:
            cmd.extend(["-t", str(threads)])
        if backend.key in ("llama-vulkan-mtp", "llama-sycl-mtp"):
            cmd.extend(["--spec-type", "draft-mtp"])
            mtp_files = sorted(model.path.parent.glob("mtp-*.gguf"))
            if mtp_files:
                cmd.extend(["-md", str(mtp_files[0]), "-ngld", "99"])
        elif backend.key in ("llama-vulkan-dspark", "llama-sycl-dspark"):
            cmd.extend(["--spec-type", "draft-dspark"])
            dspark_files = sorted(model.path.parent.glob("dspark-*.gguf"))
            if dspark_files:
                cmd.extend(["-md", str(dspark_files[0]), "-ngld", "99"])

    cmd.extend(backend.extra_args)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    LOG.info("Starting %s server for %s on http://%s:%d (ctx=%d, log=%s)...", backend.key, model.label, host, port, ctx_size, log_path.name)
    LOG.debug("Server cmd: %s", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
        env=backend.env,
    )
    return proc, log_f


def stream_chat_turn(
    host: str,
    port: int,
    messages: list[dict[str, str]],
    max_tokens: int,
    think: bool,
    on_token: callable | None = None,
) -> dict[str, object]:
    payload = {
        "model": "bench",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
        "think": think,
    }
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=600.0)
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"POST /v1/chat/completions returned HTTP {resp.status}: {err}")

    events: list[tuple[float, str, str]] = []
    text_parts: list[str] = []
    usage: dict[str, int] = {}
    timings: dict[str, float] = {}
    t_req_start = time.perf_counter()

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", "replace").strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        if isinstance(obj.get("usage"), dict):
            for k, v in obj["usage"].items():
                if isinstance(v, (int, float)):
                    usage[k] = int(v)
        if isinstance(obj.get("timings"), dict):
            for k, v in obj["timings"].items():
                if isinstance(v, (int, float)):
                    timings[k] = float(v)

        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        r_piece = delta.get("reasoning_content") or ""
        c_piece = delta.get("content") or ""
        if r_piece or c_piece:
            ts = time.perf_counter()
            phase = "think" if r_piece else "text"
            events.append((ts, phase, r_piece or c_piece))
            if c_piece:
                text_parts.append(c_piece)
            if on_token is not None:
                on_token(len(events), ts - t_req_start)

    conn.close()
    t_req_end = time.perf_counter()
    return {
        "events": events,
        "assistant_text": "".join(text_parts),
        "usage": usage,
        "timings": timings,
        "wall_s": t_req_end - t_req_start,
    }


def run_tg_server_stream(
    backend: BackendSpec,
    model: ModelSpec,
    port: int,
    ctx_size: int,
    tg_target: int,
    threads: int,
    think: bool,
    window: int,
    out_dir: Path,
    progress: Progress,
    stage_task: TaskID,
    overall_task: TaskID,
) -> tuple[list[TgTraceRow], TgSummaryRow | None]:
    host = "127.0.0.1"
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model.label)
    log_path = out_dir / "logs" / f"server_{backend.key}_{backend.commit}_{safe_model}.log"
    proc, log_f = spawn_server(backend, model, host, port, ctx_size, threads, think, log_path)
    trace_rows: list[TgTraceRow] = []

    try:
        wait_for_server_health(host, port, proc, log_path, timeout_s=600.0)
        LOG.info("%s server ready on port %d", backend.key, port)

        if backend.key == "lfmolith-mtp":
            srv_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            if "mtp: on" not in srv_log:
                LOG.info(
                    "  mtp unavailable | %-12s | %-24s | skipping duplicate trace (no 'mtp: on' in server log)",
                    backend.key,
                    model.label,
                )
                progress.advance(stage_task, tg_target)
                progress.advance(overall_task, 1)
                return [], None
        elif backend.key in ("llama-vulkan-mtp", "llama-sycl-mtp"):
            srv_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            if "creating MTP draft context" not in srv_log and "loading draft model" not in srv_log:
                LOG.info(
                    "  mtp unavailable | %-12s | %-24s | skipping duplicate trace (no MTP init in server log)",
                    backend.key,
                    model.label,
                )
                progress.advance(stage_task, tg_target)
                progress.advance(overall_task, 1)
                return [], None

        messages: list[dict[str, str]] = [{"role": "user", "content": DEFAULT_TG_PROMPT}]
        total_gen = 0
        total_prompt = 0
        last_pp_tps = 0.0
        total_tg_ms = 0.0
        total_wall_s = 0.0
        turn = 0
        max_turns = 8
        last_ctx_pos = 0
        w = max(1, window)
        reported_progress = 0

        while total_gen < tg_target and turn < max_turns:
            ctx_remaining = ctx_size - max(last_ctx_pos, total_gen) - 256
            if ctx_remaining < 16:
                break
            turn_budget = min(tg_target - total_gen, ctx_remaining)
            if turn_budget <= 0:
                break

            turn_base_gen = total_gen
            last_update_t = 0.0

            def on_tok(chunk_count: int, elapsed: float) -> None:
                nonlocal last_update_t, reported_progress
                if elapsed - last_update_t < 0.2:
                    return
                last_update_t = elapsed
                approx_gen = min(tg_target, turn_base_gen + chunk_count)
                delta_adv = max(0, approx_gen - reported_progress)
                if delta_adv > 0:
                    progress.advance(stage_task, delta_adv)
                    reported_progress += delta_adv
                inst_est = chunk_count / max(elapsed, 1e-6)
                progress.update(
                    stage_task,
                    description=f"[cyan]{backend.key}[/cyan] tg {approx_gen}/{tg_target} (~{inst_est:.1f} tok/s)",
                )

            res = stream_chat_turn(host, port, messages, max_tokens=turn_budget, think=think, on_token=on_tok)
            events: list[tuple[float, str, str]] = res["events"]  # type: ignore[assignment]
            usage: dict[str, int] = res["usage"]  # type: ignore[assignment]
            timings: dict[str, float] = res["timings"]  # type: ignore[assignment]
            wall_s = float(res["wall_s"])  # type: ignore[arg-type]
            assistant_text = str(res["assistant_text"])

            turn_gen = usage.get("completion_tokens", len(events))
            turn_prompt = usage.get("prompt_tokens", 0)
            if turn_gen <= 0:
                LOG.warning("%s returned 0 tokens on turn %d; stopping TG trace", backend.key, turn)
                break

            if turn == 0:
                total_prompt = turn_prompt
                last_pp_tps = float(timings.get("prompt_per_second", 0.0))

            # Advance remaining exact token progress for this turn
            exact_done = min(tg_target, total_gen + turn_gen)
            if exact_done > reported_progress:
                progress.advance(stage_task, exact_done - reported_progress)
                reported_progress = exact_done

            n_ev = max(1, len(events))
            tok_per_ev = turn_gen / n_ev
            prev_ts = events[0][0] if events else 0.0
            turn_pred_ms = float(timings.get("predicted_ms", 0.0))
            if turn_pred_ms <= 0.0 and len(events) > 1:
                turn_pred_ms = (events[-1][0] - events[0][0]) * 1000.0
            total_tg_ms += turn_pred_ms
            total_wall_s += wall_s

            # First token timestamp marks transition after prompt prefill; start per-token dt from index 1.
            turn_start_ts = events[0][0] if events else 0.0
            turn_ctx_base = turn_prompt if turn_prompt > 0 else max(total_prompt, last_ctx_pos)
            turn_ev_history: list[tuple[float, int]] = []
            turn_avg_fallback = (turn_gen / (turn_pred_ms / 1000.0)) if turn_pred_ms > 0 else 0.0
            for idx, (ts, phase, _) in enumerate(events):
                gen_tok = total_gen + max(1, round((idx + 1) * tok_per_ev))
                ctx_pos = turn_ctx_base + max(1, round((idx + 1) * tok_per_ev))
                if idx == 0:
                    dt_ms = (turn_pred_ms / turn_gen) if turn_pred_ms > 0 else 0.0
                else:
                    dt_ms = max(0.05, (ts - prev_ts) * 1000.0)
                prev_ts = ts
                inst_tps = (1000.0 * tok_per_ev) / max(dt_ms, 0.05)
                turn_ev_history.append((ts, gen_tok))
                if idx < 2 or (idx < w and (ts - turn_start_ts) < 0.05):
                    roll = turn_avg_fallback if turn_avg_fallback > 0 else inst_tps
                elif idx < w:
                    roll = (gen_tok - turn_base_gen) / max(ts - turn_start_ts, 1e-4)
                else:
                    prev_w_ts, prev_w_gen_tok = turn_ev_history[idx - w]
                    roll = (gen_tok - prev_w_gen_tok) / max(ts - prev_w_ts, 1e-4)
                turn_elapsed_s = max(ts - turn_start_ts, 1e-4)
                avg_tps = (idx * tok_per_ev) / turn_elapsed_s if idx > 0 else inst_tps

                trace_rows.append(
                    TgTraceRow(
                        backend=backend.key,
                        commit=backend.commit,
                        model=model.label,
                        model_file=model.filename,
                        turn=turn,
                        gen_tok=gen_tok,
                        ctx_pos=ctx_pos,
                        dt_ms=round(dt_ms, 3),
                        tps=round(inst_tps, 2),
                        rolling_tps=round(roll, 2),
                        avg_tps=round(avg_tps, 2),
                        phase=phase,
                    )
                )

            total_gen += turn_gen
            last_ctx_pos = max(last_ctx_pos, max(total_prompt, turn_prompt) + turn_gen)
            LOG.info(
                "  tg turn %d | %-12s | %-24s | +%d tok (total %d) | srv_tg=%.2f tok/s | ctx~%d",
                turn,
                backend.key,
                model.label,
                turn_gen,
                total_gen,
                float(timings.get("predicted_per_second", 0.0)),
                max(total_prompt, turn_prompt) + turn_gen,
            )

            if not assistant_text.strip():
                assistant_text = "(continued)"
            messages.append({"role": "assistant", "content": assistant_text})
            messages.append({"role": "user", "content": CONTINUE_TG_PROMPT})
            turn += 1

        # Complete overall progress contribution cleanly even if generation stopped slightly shy
        if reported_progress < tg_target:
            progress.advance(stage_task, tg_target - reported_progress)
        progress.advance(overall_task, 1)

        agg_tg_tps = (total_gen / (total_tg_ms / 1000.0)) if total_tg_ms > 0 else 0.0
        summary = TgSummaryRow(
            backend=backend.key,
            commit=backend.commit,
            model=model.label,
            model_file=model.filename,
            prompt_tokens=total_prompt,
            gen_tokens=total_gen,
            pp_tps=round(last_pp_tps, 2),
            tg_tps=round(agg_tg_tps, 2),
            wall_s=round(total_wall_s, 2),
            tg_target=tg_target,
            ctx_size=ctx_size,
            think=think,
        )
        return trace_rows, summary
    finally:
        terminate_process(proc, f"{backend.key}-server")
        log_f.close()


_WRITTEN_FILES: list[Path] = []


def _record_written(path: Path) -> None:
    if path not in _WRITTEN_FILES:
        _WRITTEN_FILES.append(path)


def _git_commit_written(paths: list[Path], subject: str) -> str | None:
    rels: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        try:
            rels.append(p.resolve().relative_to(REPO_ROOT.resolve()).as_posix())
        except ValueError:
            pass
    if not rels:
        return None
    subprocess.run(["git", "add", "--", *rels], cwd=REPO_ROOT, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO_ROOT).returncode == 0:
        return None
    subprocess.run(["git", "commit", "-m", subject], cwd=REPO_ROOT, check=True)
    out = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return out or None


def write_pp_csv(path: Path, rows: Iterable[PpRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["backend", "commit", "model", "model_file", "pp_size", "depth", "reps", "tps_median", "tps_std"])
        for r in rows:
            w.writerow([r.backend, r.commit, r.model, r.model_file, r.pp_size, r.depth, r.reps, r.tps_median, r.tps_std])
    _record_written(path)


def write_tg_trace_csv(path: Path, rows: Iterable[TgTraceRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["backend", "commit", "model", "model_file", "turn", "gen_tok", "ctx_pos", "dt_ms", "tps", "rolling_tps", "avg_tps", "phase"]
        )
        for r in rows:
            w.writerow(
                [r.backend, r.commit, r.model, r.model_file, r.turn, r.gen_tok, r.ctx_pos, r.dt_ms, r.tps, r.rolling_tps, r.avg_tps, r.phase]
            )
    _record_written(path)


def write_tg_summary_csv(path: Path, rows: Iterable[TgSummaryRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "backend",
                "commit",
                "model",
                "model_file",
                "prompt_tokens",
                "gen_tokens",
                "pp_tps",
                "tg_tps",
                "wall_s",
                "tg_target",
                "ctx_size",
                "think",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.backend,
                    r.commit,
                    r.model,
                    r.model_file,
                    r.prompt_tokens,
                    r.gen_tokens,
                    r.pp_tps,
                    r.tg_tps,
                    r.wall_s,
                    r.tg_target,
                    r.ctx_size,
                    int(r.think),
                ]
            )
    _record_written(path)


def read_pp_csvs(paths: Iterable[Path]) -> list[PpRow]:
    out: list[PpRow] = []
    for p in paths:
        with p.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out.append(
                    PpRow(
                        backend=row["backend"],
                        commit=row["commit"],
                        model=row["model"],
                        model_file=row["model_file"],
                        pp_size=int(row["pp_size"]),
                        depth=int(row["depth"]),
                        reps=int(row["reps"]),
                        tps_median=float(row["tps_median"]),
                        tps_std=float(row.get("tps_std", 0.0) or 0.0),
                    )
                )
    return out


def read_tg_trace_csvs(paths: Iterable[Path]) -> list[TgTraceRow]:
    out: list[TgTraceRow] = []
    for p in paths:
        with p.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out.append(
                    TgTraceRow(
                        backend=row["backend"],
                        commit=row["commit"],
                        model=row["model"],
                        model_file=row["model_file"],
                        turn=int(row["turn"]),
                        gen_tok=int(row["gen_tok"]),
                        ctx_pos=int(row["ctx_pos"]),
                        dt_ms=float(row["dt_ms"]),
                        tps=float(row["tps"]),
                        rolling_tps=float(row["rolling_tps"]),
                        avg_tps=float(row["avg_tps"]),
                        phase=row.get("phase", "text"),
                    )
                )
    return out


def read_tg_summary_csvs(paths: Iterable[Path]) -> list[TgSummaryRow]:
    out: list[TgSummaryRow] = []
    for p in paths:
        with p.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                think_raw = str(row.get("think", "1")).strip().lower()
                think_val = think_raw not in ("0", "false", "no")
                out.append(
                    TgSummaryRow(
                        backend=row["backend"],
                        commit=row["commit"],
                        model=row["model"],
                        model_file=row["model_file"],
                        prompt_tokens=int(row["prompt_tokens"]),
                        gen_tokens=int(row["gen_tokens"]),
                        pp_tps=float(row["pp_tps"]),
                        tg_tps=float(row["tg_tps"]),
                        wall_s=float(row["wall_s"]),
                        tg_target=int(row.get("tg_target") or 0),
                        ctx_size=int(row.get("ctx_size") or 0),
                        think=think_val,
                    )
                )
    return out


def build_model_alias_map(models: Iterable[ModelSpec]) -> dict[str, tuple[str, str]]:
    aliases: dict[str, tuple[str, str]] = {}
    for m in models:
        aliases[m.filename] = (m.label, m.filename)
        aliases[m.resolved_filename] = (m.label, m.filename)
    return aliases


def dedup_pp_rows(rows: Iterable[PpRow], aliases: dict[str, tuple[str, str]]) -> tuple[list[PpRow], bool]:
    by_key: dict[tuple[str, str, str, int, int, int], PpRow] = {}
    changed = False
    for r in rows:
        label, fname = aliases.get(r.model_file, (r.model, r.model_file))
        if label != r.model or fname != r.model_file:
            changed = True
            r = PpRow(r.backend, r.commit, label, fname, r.pp_size, r.depth, r.reps, r.tps_median, r.tps_std)
        key = (r.backend, r.commit, r.model_file, r.pp_size, r.depth, r.reps)
        if key in by_key:
            changed = True
        by_key[key] = r
    return list(by_key.values()), changed


def dedup_tg_trace_rows(
    rows: Iterable[TgTraceRow], aliases: dict[str, tuple[str, str]]
) -> tuple[list[TgTraceRow], bool]:
    by_key: dict[tuple[str, str, str, int, int], TgTraceRow] = {}
    changed = False
    for r in rows:
        label, fname = aliases.get(r.model_file, (r.model, r.model_file))
        if label != r.model or fname != r.model_file:
            changed = True
            r = TgTraceRow(
                r.backend, r.commit, label, fname, r.turn, r.gen_tok, r.ctx_pos, r.dt_ms, r.tps, r.rolling_tps, r.avg_tps, r.phase
            )
        key = (r.backend, r.commit, r.model_file, r.turn, r.gen_tok)
        if key in by_key:
            changed = True
        by_key[key] = r
    return list(by_key.values()), changed


def dedup_tg_summary_rows(
    rows: Iterable[TgSummaryRow], aliases: dict[str, tuple[str, str]]
) -> tuple[list[TgSummaryRow], bool]:
    by_key: dict[tuple[str, str, str, int, int, bool], TgSummaryRow] = {}
    changed = False
    for s in rows:
        label, fname = aliases.get(s.model_file, (s.model, s.model_file))
        if label != s.model or fname != s.model_file:
            changed = True
            s = TgSummaryRow(
                s.backend,
                s.commit,
                label,
                fname,
                s.prompt_tokens,
                s.gen_tokens,
                s.pp_tps,
                s.tg_tps,
                s.wall_s,
                s.tg_target,
                s.ctx_size,
                s.think,
            )
        key = (s.backend, s.commit, s.model_file, s.tg_target, s.ctx_size, s.think)
        if key in by_key:
            changed = True
        by_key[key] = s
    return list(by_key.values()), changed


def _minimal_config(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return chart.configure(
        background="#ffffff",
        font=FONT_SANS,
        title=alt.TitleConfig(
            font=FONT_SANS,
            fontSize=15,
            fontWeight=600,
            color="#111827",
            anchor="start",
            offset=12,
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


def _backend_legend_label(backend: str) -> str:
    return BACKEND_LABELS.get(backend, backend)


def _backend_color_scale(backends_present: list[str]) -> alt.Scale:
    ordered = [b for b in BACKEND_ORDER if b in backends_present] + [b for b in backends_present if b not in BACKEND_ORDER]
    domain = [_backend_legend_label(b) for b in ordered]
    rng = [BACKEND_COLORS.get(b, "#64748b") for b in ordered]
    return alt.Scale(domain=domain, range=rng)


def _resolve_plot_snap_tag(
    pp_rows: list[PpRow],
    tg_rows: list[TgTraceRow],
    out_dir: Path,
) -> tuple[str, str]:
    """Build plot filename timestamp prefix and commit tag from benchmark rows and log filenames."""
    commit_by_backend: dict[str, str] = {}
    for r in pp_rows:
        if r.commit and r.commit != "unknown" and r.backend not in commit_by_backend:
            commit_by_backend[r.backend] = r.commit
    for r in tg_rows:
        if r.commit and r.commit != "unknown" and r.backend not in commit_by_backend:
            commit_by_backend[r.backend] = r.commit

    logs_dir = out_dir / "logs"
    if not commit_by_backend and logs_dir.is_dir():
        for log_file in sorted(logs_dir.glob("*.log")):
            m = re.match(r"^(?:pp|server)_(lfmolith-dspark|lfmolith-mtp|lfmolith|llama-vulkan-dspark|llama-vulkan-mtp|llama-vulkan|llama-sycl-dspark|llama-sycl-mtp|llama-sycl)_([^_]+)_", log_file.name)
            if m and m.group(2) != "unknown" and m.group(1) not in commit_by_backend:
                commit_by_backend[m.group(1)] = m.group(2)

    if not commit_by_backend:
        return find_git_commit_timestamp(None), "snapshot"

    ts_commit = commit_by_backend.get("lfmolith") or next(iter(commit_by_backend.values()))
    ordered = [b for b in BACKEND_ORDER if b in commit_by_backend] + [
        b for b in commit_by_backend if b not in BACKEND_ORDER
    ]
    return find_git_commit_timestamp(ts_commit), "_".join(f"{b}-{commit_by_backend[b]}" for b in ordered)


def _short_engine_label(backend: str) -> str:
    short_map = {
        "lfmolith": "lfmolith",
        "lfmolith-dspark": "lfmolith (DSpark)",
        "lfmolith-mtp": "lfmolith (MTP)",
        "llama-vulkan": "Vulkan",
        "llama-sycl": "SYCL",
        "llama-vulkan-dspark": "Vulkan (DSpark)",
        "llama-sycl-dspark": "SYCL (DSpark)",
        "llama-vulkan-mtp": "Vulkan (MTP)",
        "llama-sycl-mtp": "SYCL (MTP)",
    }
    return short_map.get(backend, _backend_legend_label(backend))


def _deoverlap_label_ys(
    targets: dict[str, float],
    y_lo: float,
    y_hi: float,
    min_sep: float,
) -> dict[str, float]:
    """De-overlap 1D label Y positions while staying as close as possible to each target Y."""
    if not targets:
        return {}
    if len(targets) == 1:
        k, v = next(iter(targets.items()))
        return {k: max(y_lo, min(y_hi, v))}

    ordered = sorted(targets.items(), key=lambda kv: (kv[1], kv[0]))
    n = len(ordered)
    ys = [v for _, v in ordered]

    # Symmetric pairwise repulsion so non-colliding labels stay at their exact target Y.
    for _ in range(16):
        moved = False
        for i in range(n - 1):
            gap = ys[i + 1] - ys[i]
            if gap < min_sep:
                push = 0.5 * (min_sep - gap)
                ys[i] -= push
                ys[i + 1] += push
                moved = True
        if ys[0] < y_lo:
            ys[0] = y_lo
        if ys[-1] > y_hi:
            ys[-1] = y_hi
        if not moved:
            break

    # Final strict forward + backward pass to guarantee min_sep.
    for i in range(1, n):
        if ys[i] - ys[i - 1] < min_sep:
            ys[i] = ys[i - 1] + min_sep
    if ys[-1] > y_hi:
        ys[-1] = y_hi
        for i in range(n - 2, -1, -1):
            if ys[i + 1] - ys[i] < min_sep:
                ys[i] = ys[i + 1] - min_sep

    return {ordered[i][0]: ys[i] for i in range(n)}


def _spread_label_ys(
    items: list[tuple[str, float, float, float]],
    y_lo: float,
    y_hi: float,
    min_frac: float = 0.13,
) -> dict[str, float]:
    """Compute non-overlapping label Y positions clearing each curve's local [seg_lo, seg_hi] band."""
    if not items:
        return {}
    span = max(y_hi - y_lo, 1e-6)
    min_sep = span * min_frac
    pad = span * 0.095
    # items: (series, seg_mid, seg_lo, seg_hi)
    ordered = sorted(items, key=lambda t: t[1])  # low -> high

    placed: list[tuple[str, float]] = []
    n = len(ordered)
    for i, (series, seg_mid, seg_lo, seg_hi) in enumerate(ordered):
        if i == n - 1:
            target = seg_hi + pad
        elif i == 0:
            target = seg_lo - pad
        else:
            gap_up = ordered[i + 1][2] - seg_hi
            gap_dn = seg_lo - ordered[i - 1][3]
            if gap_up >= gap_dn:
                target = (seg_hi + ordered[i + 1][2]) / 2.0 if 0.0 < gap_up < 2.0 * pad else seg_hi + pad
            else:
                target = (ordered[i - 1][3] + seg_lo) / 2.0 if 0.0 < gap_dn < 2.0 * pad else seg_lo - pad
        placed.append((series, target))

    # Enforce strict minimum vertical gap from bottom to top, keeping lowest inside [y_lo, ...].
    ys = [p[1] for p in placed]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_sep:
            ys[i] = ys[i - 1] + min_sep

    return {placed[i][0]: ys[i] for i in range(len(placed))}


def _text_layer_with_halo(
    data: alt.InlineData,
    x_enc: alt.X,
    color_scale: alt.Scale,
    align: str = "right",
    dx: int = -4,
    font_size: float = 10.5,
    y_scale: alt.Scale | None = None,
    clip: bool = False,
) -> alt.LayerChart:
    halo_width = 4 if font_size >= 10.0 else 3
    y_enc = alt.Y("label_y:Q", scale=y_scale) if y_scale is not None else alt.Y("label_y:Q")
    halo = (
        alt.Chart(data)
        .mark_text(
            align=align,
            baseline="middle",
            dx=dx,
            font=FONT_SANS,
            fontSize=font_size,
            fontWeight=600,
            color="#ffffff",
            stroke="#ffffff",
            strokeWidth=halo_width,
            strokeJoin="round",
            clip=clip,
        )
        .encode(x=x_enc, y=y_enc, text="label:N")
    )
    fg = (
        alt.Chart(data)
        .mark_text(
            align=align,
            baseline="middle",
            dx=dx,
            font=FONT_SANS,
            fontSize=font_size,
            fontWeight=600,
            clip=clip,
        )
        .encode(
            x=x_enc,
            y=y_enc,
            text="label:N",
            color=alt.Color("series:N", scale=color_scale, legend=None),
        )
    )
    return alt.layer(halo, fg)


def _format_pp_end_label(series_label: str, val: float) -> str:
    val_str = f"{val:.0f}" if val >= 10.0 else f"{val:.1f}"
    return f"{series_label} · {val_str}"


def build_pp_chart(pp_rows: list[PpRow]) -> alt.TopLevelMixin:
    alt.data_transformers.disable_max_rows()
    backends_present = list(dict.fromkeys(r.backend for r in pp_rows))
    models_present = list(dict.fromkeys(r.model for r in pp_rows))
    depths_present = sorted({r.depth for r in pp_rows})
    single_depth = len(depths_present) == 1
    color_scale = _backend_color_scale(backends_present)

    def _build_panel(
        m_rows: list[PpRow],
        pp_order: list[str],
        y_domain: list[float],
        depth_v: int,
        end_labels: list[dict[str, str | float]],
        label_align: str,
        label_dx: int,
        label_font_size: float,
        show_x_axis: bool,
        show_x_title: bool,
        show_y_axis: bool,
        show_y_title: bool,
        panel_title: str | alt.TitleParams,
    ) -> alt.TopLevelMixin:
        d_data = [
            {
                "series": _backend_legend_label(r.backend),
                "depth": r.depth,
                "pp_size": str(r.pp_size),
                "pp_num": r.pp_size,
                "tps_median": r.tps_median,
            }
            for r in m_rows
            if r.depth == depth_v
        ]
        src = alt.InlineData(values=d_data)
        x_axis = (
            alt.Axis(labelAngle=0, title="Prompt Size (tokens)" if show_x_title else None)
            if show_x_axis
            else alt.Axis(labels=False, ticks=False, title=None)
        )
        y_axis = alt.Axis() if show_y_axis else alt.Axis(labels=False, ticks=False, domain=False)
        y_title = "Prefill (pp tok/s)" if show_y_title else None
        y_scale = alt.Scale(domain=y_domain)

        base = alt.Chart(src)
        lines = base.mark_line(strokeWidth=2.0).encode(
            x=alt.X("pp_size:O", sort=pp_order, axis=x_axis),
            y=alt.Y("tps_median:Q", title=y_title, axis=y_axis, scale=y_scale),
            color=alt.Color("series:N", scale=color_scale, legend=None),
        )
        pts = base.mark_circle(size=42, opacity=0.95).encode(
            x=alt.X("pp_size:O", sort=pp_order, axis=x_axis),
            y=alt.Y("tps_median:Q", scale=y_scale),
            color=alt.Color("series:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("series:N", title="Backend"),
                alt.Tooltip("depth:Q", title="KV Depth"),
                alt.Tooltip("pp_num:Q", title="PP Size"),
                alt.Tooltip("tps_median:Q", title="PP tok/s", format=".1f"),
            ],
        )
        layers: list[alt.Chart | alt.LayerChart] = [lines, pts]
        if end_labels:
            lbl_src = alt.InlineData(values=end_labels)
            layers.append(
                _text_layer_with_halo(
                    lbl_src,
                    alt.X("pp_size:O", sort=pp_order),
                    color_scale,
                    align=label_align,
                    dx=label_dx,
                    font_size=label_font_size,
                    y_scale=y_scale,
                    clip=False,
                )
            )
        panel_w = max(320, 44 * len(pp_order)) if single_depth else 220
        return alt.layer(*layers).properties(width=panel_w, height=175, title=panel_title)

    def _build_ratio_strip(
        m_rows: list[PpRow],
        pp_order: list[str],
        depth_v: int,
        anchor_pp: int,
        label_align: str,
        label_dx: int,
        label_font_size: float,
        show_x_title: bool,
        show_y_axis: bool,
        show_y_title: bool,
    ) -> alt.TopLevelMixin | None:
        by_backend: dict[str, dict[int, float]] = {}
        for r in m_rows:
            if r.depth == depth_v:
                by_backend.setdefault(r.backend, {})[r.pp_size] = r.tps_median
        lf_map = by_backend.get("lfmolith")
        if not lf_map:
            return None

        ratio_data: list[dict[str, str | int | float]] = []
        end_targets_log2: dict[str, float] = {}
        end_meta: dict[str, tuple[str, str]] = {}
        for b_key, b_map in by_backend.items():
            if b_key == "lfmolith":
                continue
            s_lbl = _backend_legend_label(b_key)
            for pp_str in pp_order:
                pp_num = int(pp_str)
                lf_v = lf_map.get(pp_num)
                b_v = b_map.get(pp_num)
                if lf_v is not None and b_v is not None and lf_v > 0.0 and b_v > 0.0:
                    ratio_v = b_v / lf_v
                    ratio_data.append(
                        {
                            "series": s_lbl,
                            "pp_size": pp_str,
                            "pp_num": pp_num,
                            "ratio": ratio_v,
                        }
                    )
                    if pp_num == anchor_pp:
                        end_targets_log2[s_lbl] = math.log2(ratio_v)
                        end_meta[s_lbl] = (
                            f"{_short_engine_label(b_key)} · {ratio_v:.2f}×",
                            s_lbl,
                        )
        if not ratio_data:
            return None

        all_ratios = [float(d["ratio"]) for d in ratio_data]
        min_r = min(all_ratios)
        max_r = max(all_ratios)
        all_pow2 = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
        tick_lo = max([t for t in all_pow2 if t <= min(min_r, 0.5)], default=0.125)
        tick_hi = min([t for t in all_pow2 if t >= max(max_r, 2.0)], default=16.0)
        ratio_ticks = [t for t in all_pow2 if tick_lo <= t <= tick_hi]
        ratio_domain = [tick_lo * 0.92, tick_hi * 1.08]
        ratio_scale = alt.Scale(type="log", base=2, domain=ratio_domain)

        y_axis = (
            alt.Axis(values=ratio_ticks, labelExpr="datum.value == 1 ? '1.0×' : datum.value + '×'")
            if show_y_axis
            else alt.Axis(values=ratio_ticks, labels=False, ticks=False, domain=False)
        )
        y_title = "Ratio (vs lfmolith)" if show_y_title else None
        x_axis = alt.Axis(labelAngle=0, title="Prompt Size (tokens)" if show_x_title else None)

        ref_rule = (
            alt.Chart(alt.InlineData(values=[{"ref": 1.0}]))
            .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, color="#6b7280", opacity=0.9)
            .encode(y=alt.Y("ref:Q", scale=ratio_scale))
        )
        r_src = alt.InlineData(values=ratio_data)
        r_base = alt.Chart(r_src)
        r_lines = r_base.mark_line(strokeWidth=1.8).encode(
            x=alt.X("pp_size:O", sort=pp_order, axis=x_axis),
            y=alt.Y("ratio:Q", title=y_title, axis=y_axis, scale=ratio_scale),
            color=alt.Color("series:N", scale=color_scale, legend=None),
        )
        r_pts = r_base.mark_circle(size=32, opacity=0.95).encode(
            x=alt.X("pp_size:O", sort=pp_order, axis=x_axis),
            y=alt.Y("ratio:Q", scale=ratio_scale),
            color=alt.Color("series:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("series:N", title="Engine"),
                alt.Tooltip("pp_num:Q", title="PP Size"),
                alt.Tooltip("ratio:Q", title="engine / lfmolith", format=".2f"),
            ],
        )
        r_layers: list[alt.Chart | alt.LayerChart] = [ref_rule, r_lines, r_pts]

        if end_targets_log2:
            lf_lbl = _backend_legend_label("lfmolith")
            end_targets_log2[lf_lbl] = 0.0
            end_meta[lf_lbl] = ("lfmolith · 1.0×", lf_lbl)
            log_lo = math.log2(ratio_domain[0])
            log_hi = math.log2(ratio_domain[1])
            min_sep_log = max(0.35, (log_hi - log_lo) * 0.16)
            spread_log = _deoverlap_label_ys(end_targets_log2, log_lo + 0.08, log_hi - 0.08, min_sep=min_sep_log)
            lbl_rows = [
                {
                    "pp_size": str(anchor_pp),
                    "label_y": 2.0 ** spread_log[s_lbl],
                    "label": end_meta[s_lbl][0],
                    "series": end_meta[s_lbl][1],
                }
                for s_lbl in spread_log
            ]
            r_layers.append(
                _text_layer_with_halo(
                    alt.InlineData(values=lbl_rows),
                    alt.X("pp_size:O", sort=pp_order),
                    color_scale,
                    align=label_align,
                    dx=label_dx,
                    font_size=label_font_size,
                    y_scale=ratio_scale,
                    clip=False,
                )
            )
        panel_w = max(320, 44 * len(pp_order)) if single_depth else 220
        return alt.layer(*r_layers).properties(width=panel_w, height=96)

    # Facet manually so each model keeps an independent Y scale.
    model_rows: list[alt.TopLevelMixin] = []
    for m_idx, model_name in enumerate(models_present):
        m_rows = [r for r in pp_rows if r.model == model_name]
        pp_order = [str(p) for p in sorted({r.pp_size for r in m_rows})]
        max_y = max((r.tps_median for r in m_rows), default=1.0)
        y_domain = [0.0, max_y * 1.12]

        anchor_pp = int(pp_order[-1])
        end_labels_by_depth: dict[int, list[dict[str, str | float]]] = {}
        all_lbl_ys: list[float] = []
        for depth_v in depths_present:
            by_series: dict[str, dict[int, float]] = {}
            for r in m_rows:
                if r.depth == depth_v:
                    lbl = _backend_legend_label(r.backend)
                    by_series.setdefault(lbl, {})[r.pp_size] = r.tps_median
            targets = {
                lbl: pts_map[anchor_pp]
                for lbl, pts_map in by_series.items()
                if anchor_pp in pts_map
            }
            spread = _deoverlap_label_ys(targets, 0.0, max_y * 1.08, min_sep=max_y * 0.095)
            end_labels_by_depth[depth_v] = [
                {
                    "pp_size": str(anchor_pp),
                    "label_y": spread[lbl],
                    "label": _format_pp_end_label(lbl, targets[lbl]),
                    "series": lbl,
                }
                for lbl in spread
            ]
            all_lbl_ys.extend(spread.values())

        if all_lbl_ys:
            y_domain[0] = min(0.0, min(all_lbl_ys) - max_y * 0.05)
            y_domain[1] = max(y_domain[1], max(all_lbl_ys) + max_y * 0.06)

        if single_depth:
            depth_v = depths_present[0]
            ratio_strip = _build_ratio_strip(
                m_rows=m_rows,
                pp_order=pp_order,
                depth_v=depth_v,
                anchor_pp=anchor_pp,
                label_align="left",
                label_dx=8,
                label_font_size=9.5,
                show_x_title=True,
                show_y_axis=True,
                show_y_title=(m_idx == 0),
            )
            panel = _build_panel(
                m_rows=m_rows,
                pp_order=pp_order,
                y_domain=y_domain,
                depth_v=depth_v,
                end_labels=end_labels_by_depth.get(depth_v, []),
                label_align="left",
                label_dx=8,
                label_font_size=9.5,
                show_x_axis=(ratio_strip is None),
                show_x_title=(ratio_strip is None),
                show_y_axis=True,
                show_y_title=(m_idx == 0),
                panel_title=alt.TitleParams(text=model_name, fontSize=12.5, fontWeight=600, anchor="start", offset=6),
            )
            if ratio_strip is not None:
                model_rows.append(
                    alt.vconcat(panel, ratio_strip, spacing=6, resolve=alt.Resolve(scale=alt.ScaleResolveMap(x="shared")))
                )
            else:
                model_rows.append(panel)
        else:
            show_x_title = m_idx == len(models_present) - 1
            col_charts: list[alt.TopLevelMixin] = []
            for d_idx, depth_v in enumerate(depths_present):
                is_last_col = d_idx == len(depths_present) - 1
                lbl_align = "left" if is_last_col else "right"
                lbl_dx = 8 if is_last_col else -4
                lbl_fs = 9.0 if is_last_col else 8.0
                col_title = f"depth = {depth_v}" if m_idx == 0 else ""
                ratio_strip = _build_ratio_strip(
                    m_rows=m_rows,
                    pp_order=pp_order,
                    depth_v=depth_v,
                    anchor_pp=anchor_pp,
                    label_align=lbl_align,
                    label_dx=lbl_dx,
                    label_font_size=lbl_fs,
                    show_x_title=show_x_title,
                    show_y_axis=(d_idx == 0),
                    show_y_title=(d_idx == 0),
                )
                pp_panel = _build_panel(
                    m_rows=m_rows,
                    pp_order=pp_order,
                    y_domain=y_domain,
                    depth_v=depth_v,
                    end_labels=end_labels_by_depth.get(depth_v, []),
                    label_align=lbl_align,
                    label_dx=lbl_dx,
                    label_font_size=lbl_fs,
                    show_x_axis=(ratio_strip is None),
                    show_x_title=(ratio_strip is None and show_x_title),
                    show_y_axis=(d_idx == 0),
                    show_y_title=(d_idx == 0),
                    panel_title=col_title,
                )
                if ratio_strip is not None:
                    col_charts.append(
                        alt.vconcat(
                            pp_panel,
                            ratio_strip,
                            spacing=6,
                            resolve=alt.Resolve(scale=alt.ScaleResolveMap(x="shared")),
                        )
                    )
                else:
                    col_charts.append(pp_panel)
            row_chart = alt.hconcat(*col_charts, spacing=16).properties(
                title=alt.TitleParams(text=model_name, fontSize=12.5, fontWeight=600, anchor="start", offset=6)
            )
            model_rows.append(row_chart)

    if single_depth:
        title = (
            f"Prefill Throughput Comparison (depth = {depths_present[0]}) — lfmolith vs llama.cpp"
            if depths_present[0] != 0
            else "Prefill Throughput Comparison — lfmolith vs llama.cpp"
        )
        h_spacing = 120 if len(model_rows) > 1 else 18
        combined = alt.hconcat(*model_rows, spacing=h_spacing).properties(title=title)
    else:
        combined = alt.vconcat(*model_rows, spacing=18).properties(
            title="Prefill Throughput Comparison — lfmolith vs llama.cpp"
        )
    return _minimal_config(combined)


def _pick_tg_anchor_labels(
    per_series: dict[str, list[TgTraceRow]],
    x_field: str = "ctx_pos",
    mean_by_backend: dict[str, float] | None = None,
) -> tuple[list[dict[str, str | int | float]], float, float]:
    """Choose a clean X position near the right half and de-conflict series labels vertically."""
    steady_y = [r.rolling_tps for s in per_series.values() for r in s if r.gen_tok >= 16]
    all_y = steady_y if steady_y else [r.rolling_tps for s in per_series.values() for r in s]
    if mean_by_backend:
        all_y = all_y + list(mean_by_backend.values())
    all_x = [int(getattr(r, x_field)) for s in per_series.values() for r in s]
    y_min, y_max = min(all_y), max(all_y)
    x_min, x_max = min(all_x), max(all_x)

    # Sample candidate X fractions in the right half and pick the one with largest min inter-curve gap.
    best_x = x_min + (x_max - x_min) * 0.92
    best_score = -1.0
    for frac in (0.94, 0.90, 0.85, 0.80, 0.75, 0.70, 0.62):
        cx = x_min + (x_max - x_min) * frac
        ys_at: list[float] = []
        for rows in per_series.values():
            nearest = min(rows, key=lambda r: abs(int(getattr(r, x_field)) - cx))
            ys_at.append(nearest.rolling_tps)
        ys_at.sort()
        min_gap = min((ys_at[i + 1] - ys_at[i] for i in range(len(ys_at) - 1)), default=(y_max - y_min))
        if min_gap > best_score:
            best_score = min_gap
            best_x = cx

    items: list[tuple[str, float, float, float]] = []
    anchor_x_map: dict[str, int] = {}
    text_by_series: dict[str, str] = {}
    for b_key, rows in per_series.items():
        lbl = _backend_legend_label(b_key)
        idx = min(range(len(rows)), key=lambda i: abs(int(getattr(rows[i], x_field)) - best_x))
        win_slice = [rows[j].rolling_tps for j in range(max(0, idx - 3), min(len(rows), idx + 2))]
        items.append((lbl, rows[idx].rolling_tps, min(win_slice), max(win_slice)))
        anchor_x_map[lbl] = int(getattr(rows[idx], x_field))
        if mean_by_backend and b_key in mean_by_backend:
            text_by_series[lbl] = f"{lbl} ({mean_by_backend[b_key]:.1f} tok/s)"
        else:
            text_by_series[lbl] = lbl

    span = max(y_max - y_min, 1e-6)
    min_frac = 0.14 if len(per_series) >= 5 else 0.13
    spread = _spread_label_ys(items, y_min, y_max, min_frac=min_frac)
    out = [
        {
            x_field: anchor_x_map[lbl],
            "label_y": spread[lbl],
            "label": text_by_series[lbl],
            "series": lbl,
        }
        for lbl in spread
    ]
    lo = max(0.0, min(y_min - span * 0.12, min((d["label_y"] for d in out), default=y_min) - span * 0.07))
    hi = max(y_max + span * 0.12, max((d["label_y"] for d in out), default=y_max) + span * 0.07)
    return out, lo, hi


def _bin_tg_series(
    rows: list[TgTraceRow],
    bin_size: int = 64,
) -> tuple[list[TgTraceRow], float]:
    """Aggregate per-token trace rows into exact harmonic tok/s bins plus overall mean."""
    if not rows:
        return [], 0.0
    by_turn: dict[int, list[TgTraceRow]] = {}
    for r in rows:
        by_turn.setdefault(r.turn, []).append(r)

    total_tok = 0.0
    total_ms = 0.0
    out: list[TgTraceRow] = []
    for turn_id in sorted(by_turn):
        turn_rows = by_turn[turn_id]
        n = len(turn_rows)
        if n <= 1:
            r0 = turn_rows[0]
            out.append(r0)
            total_tok += 1.0
            total_ms += max(r0.dt_ms, 1e-3)
            continue

        bins: dict[int, tuple[float, float, TgTraceRow]] = {}
        for j in range(1, n):
            cur = turn_rows[j]
            prev = turn_rows[j - 1]
            dk = float(max(1, cur.gen_tok - prev.gen_tok))
            dt = float(cur.dt_ms)
            total_tok += dk
            total_ms += dt
            bin_idx = max(0, cur.gen_tok - 1) // bin_size
            b_tok, b_ms, _ = bins.get(bin_idx, (0.0, 0.0, cur))
            bins[bin_idx] = (b_tok + dk, b_ms + dt, cur)

        sorted_bins = sorted(bins.items())
        if not sorted_bins:
            out.extend(turn_rows)
            continue

        _, (first_tok, first_ms, _) = sorted_bins[0]
        first_tps = round((1000.0 * first_tok) / max(first_ms, 1e-3), 2)
        r0 = turn_rows[0]
        out.append(
            TgTraceRow(
                backend=r0.backend,
                commit=r0.commit,
                model=r0.model,
                model_file=r0.model_file,
                turn=r0.turn,
                gen_tok=0 if r0.turn == 0 else r0.gen_tok,
                ctx_pos=max(0, r0.ctx_pos - r0.gen_tok) if r0.turn == 0 else r0.ctx_pos,
                dt_ms=r0.dt_ms,
                tps=r0.tps,
                rolling_tps=first_tps,
                avg_tps=r0.avg_tps,
                phase=r0.phase,
            )
        )
        for _, (b_tok, b_ms, r_last) in sorted_bins:
            b_tps = round((1000.0 * b_tok) / max(b_ms, 1e-3), 2)
            out.append(
                TgTraceRow(
                    backend=r_last.backend,
                    commit=r_last.commit,
                    model=r_last.model,
                    model_file=r_last.model_file,
                    turn=r_last.turn,
                    gen_tok=r_last.gen_tok,
                    ctx_pos=r_last.ctx_pos,
                    dt_ms=r_last.dt_ms,
                    tps=r_last.tps,
                    rolling_tps=b_tps,
                    avg_tps=r_last.avg_tps,
                    phase=r_last.phase,
                )
            )

    mean_tps = (1000.0 * total_tok) / max(total_ms, 1e-3) if total_tok > 0.0 else rows[0].rolling_tps
    return out, round(mean_tps, 2)


def _extract_tg_steps(
    rows: list[TgTraceRow],
) -> list[tuple[int, int, int, int, float, float]]:
    """Collapse sub-2ms SSE bursts into complete steps: (turn, gen_tok, ctx_pos, dk, dt_ms, cum_tps)."""
    by_turn: dict[int, list[TgTraceRow]] = {}
    for r in rows:
        by_turn.setdefault(r.turn, []).append(r)

    steps: list[tuple[int, int, int, int, float, float]] = []
    for turn_id in sorted(by_turn):
        turn_rows = by_turn[turn_id]
        cur_tok = 0
        cur_ms = 0.0
        cum_tok = 0
        cum_ms = 0.0
        last_r: TgTraceRow | None = None
        started = False
        for j in range(1, len(turn_rows)):
            cur = turn_rows[j]
            prev = turn_rows[j - 1]
            dk = max(1, cur.gen_tok - prev.gen_tok)
            dt = float(cur.dt_ms)
            if dt >= 2.0:
                if started and last_r is not None and cur_ms >= 2.0:
                    cum_tok += cur_tok
                    cum_ms += cur_ms
                    steps.append((turn_id, last_r.gen_tok, last_r.ctx_pos, cur_tok, cur_ms, (1000.0 * cum_tok) / cum_ms))
                started = True
                cur_tok = dk
                cur_ms = dt
                last_r = cur
            elif started:
                cur_tok += dk
                cur_ms += dt
                last_r = cur
        if started and last_r is not None and cur_ms >= 2.0:
            cum_tok += cur_tok
            cum_ms += cur_ms
            steps.append((turn_id, last_r.gen_tok, last_r.ctx_pos, cur_tok, cur_ms, (1000.0 * cum_tok) / cum_ms))
    return steps


def _cumulative_tg_series(rows: list[TgTraceRow]) -> list[TgTraceRow]:
    """Build per-turn cumulative running average series anchored from the start of each turn."""
    steps = _extract_tg_steps(rows)
    if not steps:
        return rows
    base = rows[0]
    by_turn_first: dict[int, TgTraceRow] = {}
    for r in rows:
        if r.turn not in by_turn_first:
            by_turn_first[r.turn] = r

    out: list[TgTraceRow] = []
    seen_turns: set[int] = set()
    for t_id, gt, cp, dk, dt, cum_tps in steps:
        step_tps = round((1000.0 * dk) / dt, 2)
        cum_r = round(cum_tps, 2)
        if t_id not in seen_turns:
            seen_turns.add(t_id)
            first_r = by_turn_first[t_id]
            start_cp = max(0, first_r.ctx_pos - first_r.gen_tok)
            out.append(
                TgTraceRow(
                    backend=base.backend,
                    commit=base.commit,
                    model=base.model,
                    model_file=base.model_file,
                    turn=t_id,
                    gen_tok=0,
                    ctx_pos=start_cp,
                    dt_ms=dt,
                    tps=step_tps,
                    rolling_tps=cum_r,
                    avg_tps=cum_r,
                    phase=base.phase,
                )
            )
        out.append(
            TgTraceRow(
                backend=base.backend,
                commit=base.commit,
                model=base.model,
                model_file=base.model_file,
                turn=t_id,
                gen_tok=gt,
                ctx_pos=cp,
                dt_ms=dt,
                tps=step_tps,
                rolling_tps=cum_r,
                avg_tps=cum_r,
                phase=base.phase,
            )
        )
    return out


def _tg_rows_to_dicts(
    per_series: dict[str, list[TgTraceRow]],
    x_field: str,
) -> list[dict[str, str | int | float]]:
    values: list[dict[str, str | int | float]] = []
    for b_key, s_rows in per_series.items():
        s_label = _backend_legend_label(b_key)
        for r in s_rows:
            values.append(
                {
                    "series": s_label,
                    "segment": f"{s_label}#t{r.turn}",
                    x_field: int(getattr(r, x_field)),
                    "gen_tok": r.gen_tok,
                    "rolling_tps": r.rolling_tps,
                    "tps": r.tps,
                    "avg_tps": r.avg_tps,
                }
            )
    return values


def _build_tg_panel_layers(
    raw_per_series: dict[str, list[TgTraceRow]],
    x_field: str,
    x_title: str | None,
    color_scale: alt.Scale,
    summary_means: dict[str, float],
) -> tuple[list[alt.Chart | alt.LayerChart], int]:
    """Build overlay layers: 16-tok binned background line + cumulative avg main line + mean rule."""
    b16_per_series: dict[str, list[TgTraceRow]] = {}
    cum_per_series: dict[str, list[TgTraceRow]] = {}
    mean_by_backend: dict[str, float] = {}
    for b_key, s_rows in raw_per_series.items():
        b16, calc_mean = _bin_tg_series(s_rows, bin_size=16)
        b16_per_series[b_key] = b16
        cum_per_series[b_key] = _cumulative_tg_series(s_rows)
        mean_by_backend[b_key] = summary_means.get(b_key, calc_mean)

    steady_y = [r.rolling_tps for s in b16_per_series.values() for r in s if r.gen_tok >= 16]
    steady_y += [r.rolling_tps for s in cum_per_series.values() for r in s if r.gen_tok >= 16]
    all_y = steady_y if steady_y else [r.rolling_tps for s in cum_per_series.values() for r in s]
    all_y += list(mean_by_backend.values())
    y_min = min(all_y)
    y_max = max(all_y)
    span = max(y_max - y_min, 1e-6)
    y_lo = max(0.0, y_min - span * 0.12)
    y_hi = y_max + span * 0.12

    end_targets: dict[str, float] = {}
    end_x_by_series: dict[str, int] = {}
    end_text_by_series: dict[str, str] = {}
    for b_key, s_rows in cum_per_series.items():
        if not s_rows:
            continue
        s_lbl = _backend_legend_label(b_key)
        last_row = s_rows[-1]
        mean_v = mean_by_backend.get(b_key, last_row.rolling_tps)
        end_targets[s_lbl] = last_row.rolling_tps
        end_x_by_series[s_lbl] = int(getattr(last_row, x_field))
        end_text_by_series[s_lbl] = f"{_short_engine_label(b_key)} · {mean_v:.1f}"

    min_sep = span * (0.11 if len(end_targets) >= 5 else 0.095)
    spread_ys = _deoverlap_label_ys(end_targets, y_lo + span * 0.04, y_hi - span * 0.04, min_sep=min_sep)
    label_data = [
        {
            x_field: end_x_by_series[s_lbl],
            "label_y": spread_ys[s_lbl],
            "label": end_text_by_series[s_lbl],
            "series": s_lbl,
        }
        for s_lbl in spread_ys
    ]
    if label_data:
        y_lo = max(0.0, min(y_lo, min(d["label_y"] for d in label_data) - span * 0.06))
        y_hi = max(y_hi, max(d["label_y"] for d in label_data) + span * 0.06)

    y_scale = alt.Scale(domain=[y_lo, y_hi], zero=False)

    b16_values = _tg_rows_to_dicts(b16_per_series, x_field)
    cum_values = _tg_rows_to_dicts(cum_per_series, x_field)
    mean_values = [{"series": _backend_legend_label(b), "mean_tps": mean_by_backend[b]} for b in cum_per_series]

    x_enc = alt.X(f"{x_field}:Q", title=x_title)
    mean_rule = (
        alt.Chart(alt.InlineData(values=mean_values))
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.2, opacity=0.55)
        .encode(
            y=alt.Y("mean_tps:Q", scale=y_scale),
            color=alt.Color("series:N", scale=color_scale, legend=None),
        )
    )
    b16_line = (
        alt.Chart(alt.InlineData(values=b16_values))
        .mark_line(strokeWidth=1.4, opacity=0.35, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("rolling_tps:Q", title="Decode (tg tok/s)", scale=y_scale),
            color=alt.Color("series:N", scale=color_scale, legend=None),
            detail=alt.Detail("segment:N"),
        )
    )
    cum_line = (
        alt.Chart(alt.InlineData(values=cum_values))
        .mark_line(strokeWidth=2.3, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("rolling_tps:Q", title="Decode (tg tok/s)", scale=y_scale),
            color=alt.Color("series:N", scale=color_scale, legend=None),
            detail=alt.Detail("segment:N"),
            tooltip=[
                alt.Tooltip("series:N", title="Backend"),
                alt.Tooltip(f"{x_field}:Q", title="Context Pos" if x_field == "ctx_pos" else "Generated Tokens"),
                alt.Tooltip("rolling_tps:Q", title="Cumulative Avg tok/s", format=".1f"),
            ],
        )
    )
    layers: list[alt.Chart | alt.LayerChart] = [mean_rule, b16_line, cum_line]
    if label_data:
        layers.append(
            _text_layer_with_halo(
                alt.InlineData(values=label_data),
                alt.X(f"{x_field}:Q"),
                color_scale,
                align="left",
                dx=8,
                font_size=9.5,
                y_scale=y_scale,
                clip=False,
            )
        )
    return layers, len(cum_per_series)


def _summary_means_for_model(
    tg_summaries: list[TgSummaryRow] | None,
    model_name: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if not tg_summaries:
        return out
    for s in tg_summaries:
        if s.model == model_name and s.tg_tps > 0.0:
            out[s.backend] = s.tg_tps
    return out


def build_tg_chart(
    tg_rows: list[TgTraceRow],
    downsample_max: int = 2500,
    tg_summaries: list[TgSummaryRow] | None = None,
) -> alt.TopLevelMixin:
    alt.data_transformers.disable_max_rows()
    backends_present = list(dict.fromkeys(r.backend for r in tg_rows))
    models_present = list(dict.fromkeys(r.model for r in tg_rows))
    color_scale = _backend_color_scale(backends_present)

    panels: list[alt.Chart] = []
    for m_idx, model_name in enumerate(models_present):
        m_rows = [r for r in tg_rows if r.model == model_name]
        raw_per_series: dict[str, list[TgTraceRow]] = {}
        for r in m_rows:
            raw_per_series.setdefault(r.backend, []).append(r)

        summary_means = _summary_means_for_model(tg_summaries, model_name)
        x_title = "Context Position (tokens)" if m_idx == len(models_present) - 1 else None
        layers, _ = _build_tg_panel_layers(raw_per_series, "ctx_pos", x_title, color_scale, summary_means)
        panel = alt.layer(*layers).properties(
            width=820,
            height=205,
            title=alt.TitleParams(text=model_name, fontSize=12.5, fontWeight=600, anchor="start", offset=6),
        )
        panels.append(panel)

    combined = alt.vconcat(*panels, spacing=18, resolve=alt.Resolve(scale=alt.ScaleResolveMap(x="shared"))).properties(
        title="Token Generation Speed vs Context (~4K tokens) — lfmolith vs llama.cpp"
    )
    return _minimal_config(combined)


def build_tg_per_model_chart(
    model_name: str,
    m_rows: list[TgTraceRow],
    tg_tokens: int,
    downsample_max: int = 2500,
    tg_summaries: list[TgSummaryRow] | None = None,
) -> alt.TopLevelMixin:
    alt.data_transformers.disable_max_rows()
    backends_present = list(dict.fromkeys(r.backend for r in m_rows))
    color_scale = _backend_color_scale(backends_present)

    raw_per_series: dict[str, list[TgTraceRow]] = {}
    for r in m_rows:
        raw_per_series.setdefault(r.backend, []).append(r)

    summary_means = _summary_means_for_model(tg_summaries, model_name)
    layers, n_series = _build_tg_panel_layers(raw_per_series, "gen_tok", "Generated Tokens", color_scale, summary_means)
    chart_height = 320 if n_series >= 5 else 260
    all_mtp = bool(backends_present) and all(b.endswith("-mtp") for b in backends_present)
    all_dspark = bool(backends_present) and all(b.endswith("-dspark") for b in backends_present)
    spec_tag = ", MTP only" if all_mtp else (", DSpark only" if all_dspark else "")
    chart = alt.layer(*layers).properties(
        width=680,
        height=chart_height,
        title=f"Token Generation Speed ({model_name}, ~{tg_tokens} tok, temp=0{spec_tag})",
    )
    return _minimal_config(chart)


def render_chart(chart: alt.TopLevelMixin, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".png":
        chart.save(str(out_path), scale_factor=2)
    else:
        chart.save(str(out_path))
    LOG.info("Wrote plot: %s", out_path)
    _record_written(out_path)


def print_summary_table(pp_rows: list[PpRow], tg_summaries: list[TgSummaryRow]) -> None:
    if pp_rows:
        tbl = Table(title="Prefill Throughput Summary (pp tok/s)")
        tbl.add_column("Model", style="bold")
        tbl.add_column("Backend")
        tbl.add_column("Commit", style="dim")
        tbl.add_column("Depth", justify="right")
        tbl.add_column("PP Size", justify="right")
        tbl.add_column("Median tok/s", justify="right", style="cyan")
        for r in sorted(pp_rows, key=lambda x: (x.model, x.depth, x.pp_size, x.backend)):
            tbl.add_row(r.model, r.backend, r.commit, str(r.depth), str(r.pp_size), f"{r.tps_median:.2f}")
        CONSOLE.print(tbl)

    if tg_summaries:
        tbl2 = Table(title="Token Generation Server Summary (up to ~4K tokens)")
        tbl2.add_column("Model", style="bold")
        tbl2.add_column("Backend")
        tbl2.add_column("Commit", style="dim")
        tbl2.add_column("Gen Tok", justify="right")
        tbl2.add_column("PP tok/s", justify="right")
        tbl2.add_column("TG tok/s", justify="right", style="green")
        tbl2.add_column("Wall (s)", justify="right")
        for s in sorted(tg_summaries, key=lambda x: (x.model, x.backend)):
            tbl2.add_row(
                s.model,
                s.backend,
                s.commit,
                str(s.gen_tokens),
                f"{s.pp_tps:.2f}",
                f"{s.tg_tps:.2f}",
                f"{s.wall_s:.1f}",
            )
        CONSOLE.print(tbl2)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench_compare.py",
        description="Benchmark lfmolith against llama.cpp (Vulkan & SYCL) and plot minimal comparisons.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  uv run tools/bench_compare.py \\\n"
            "    --vulkan /path/to/llama.cpp/build-vulkan \\\n"
            "    --sycl   /path/to/llama.cpp/build-sycl-full \\\n"
            "    --model /path/to/LFM3-1.7B-QAD-Q4_0.gguf \\\n"
            "    --model /path/to/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \\\n"
            "    --model /path/to/Qwen3.5-9B-Q4_0.gguf"
        ),
    )
    p.add_argument(
        "-m",
        "--model",
        dest="models",
        action="append",
        default=[],
        help="Path to a GGUF model (or Label=PATH). Repeatable; required unless --plot-only.",
    )
    p.add_argument(
        "--lfmolith",
        default=str(REPO_ROOT / "bin" / "lfmolith"),
        help="Path to lfmolith executable (default: ./bin/lfmolith)",
    )
    p.add_argument(
        "--no-lfmolith",
        dest="enable_lfmolith",
        action="store_false",
        default=True,
        help="Skip benchmarking lfmolith",
    )
    p.add_argument(
        "--lfmolith-mtp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also benchmark lfmolith serve --mtp as 'lfmolith (MTP)' (default: --no-lfmolith-mtp)",
    )
    p.add_argument(
        "--lfmolith-dspark",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also benchmark lfmolith serve --dspark as 'lfmolith (DSpark)' (default: --no-lfmolith-dspark)",
    )
    p.add_argument(
        "--vulkan",
        default=None,
        help="Path to llama.cpp build-vulkan directory (or bin/ / llama-bench executable)",
    )
    p.add_argument(
        "--sycl",
        default=None,
        help="Path to llama.cpp build-sycl-full directory (or bin/ / llama-bench executable)",
    )
    p.add_argument(
        "--llama-mtp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also benchmark llama.cpp server with --spec-type draft-mtp for --vulkan / --sycl (default: --no-llama-mtp)",
    )
    p.add_argument(
        "--llama-dspark",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also benchmark llama.cpp server with --spec-type draft-dspark for --vulkan / --sycl (default: --no-llama-dspark)",
    )
    p.add_argument(
        "--llama-base",
        dest="enable_llama_base",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Benchmark baseline llama.cpp --vulkan / --sycl (default: --llama-base)",
    )
    p.add_argument(
        "--oneapi-setvars",
        type=Path,
        default=Path("/opt/intel/oneapi/setvars.sh"),
        help="Intel oneAPI setvars.sh path sourced for SYCL runs (default: /opt/intel/oneapi/setvars.sh)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory inside the repository for CSVs & plots (default: docs/bench)",
    )
    p.add_argument(
        "--pp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run prefill (pp) sweep; --no-pp skips prefill completely (default: --pp)",
    )
    p.add_argument(
        "--pp-sizes",
        default="2,4,8,16,32,64,128,256,512,1024",
        help="Comma-separated prefill sizes (default: 2,4,8,16,32,64,128,256,512,1024)",
    )
    p.add_argument(
        "--pp-depths",
        default=None,
        help="Comma-separated KV depths for prefill sweep (overrides --pp-depth-sweep; default: 0, or 0,512,1024 with --pp-depth-sweep)",
    )
    p.add_argument(
        "--pp-depth-sweep",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Sweep multiple KV depths (0,512,1024) instead of depth 0 only (default: --no-pp-depth-sweep)",
    )
    p.add_argument(
        "--tg-tokens",
        type=int,
        default=4096,
        help="Target generated tokens for server TG streaming benchmark; 0 skips TG (default: 4096)",
    )
    p.add_argument(
        "--ctx",
        type=int,
        default=5120,
        help="Context size for server TG benchmark (default: 5120)",
    )
    p.add_argument(
        "--reps",
        type=int,
        default=3,
        help="Repetitions per point for pp sweep (default: 3)",
    )
    p.add_argument(
        "-t",
        "--threads",
        type=int,
        default=0,
        help="CPU worker thread count; 0 leaves backend default (default: 0)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=18080,
        help="TCP port used sequentially for spawned servers (default: 18080)",
    )
    p.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable <think> mode for lfmolith serve during TG benchmark (default: --think)",
    )
    p.add_argument(
        "--window",
        type=int,
        default=32,
        help="Sliding window in events for TG trace throughput smoothing (default: 32)",
    )
    p.add_argument(
        "--tg-per-model-plots",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Render 1 separate TG PNG per model instead of a combined multi-panel PNG (default: --no-tg-per-model-plots)",
    )
    p.add_argument(
        "--cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse cached CSV entries matching (backend, commit, model, matrix key); --no-cache forces re-run (default: --cache)",
    )
    p.add_argument(
        "--plot-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip running benchmarks and render plots from CSVs in --out-dir (or --csv-pp / --csv-tg)",
    )
    p.add_argument(
        "--csv-pp",
        action="append",
        type=Path,
        default=[],
        help="Explicit pp_*.csv file(s) to plot when using --plot-only",
    )
    p.add_argument(
        "--csv-tg",
        action="append",
        type=Path,
        default=[],
        help="Explicit tg_*.csv file(s) to plot when using --plot-only",
    )
    p.add_argument(
        "--commit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Commit generated benchmark CSVs and plots in a standardized git commit (default: --no-commit)",
    )
    p.add_argument(
        "--timestamp",
        default=None,
        help="Override YYYYMMDD_HHMM timestamp prefix for --plot-only output filenames",
    )
    p.add_argument(
        "--lfmolith-arg",
        action="append",
        default=[],
        help="Extra CLI flag forwarded to lfmolith (repeatable)",
    )
    p.add_argument(
        "--vulkan-arg",
        action="append",
        default=[],
        help="Extra CLI flag forwarded to llama-vulkan binaries (repeatable)",
    )
    p.add_argument(
        "--sycl-arg",
        action="append",
        default=[],
        help="Extra CLI flag forwarded to llama-sycl binaries (repeatable)",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable detailed debug logging from benchmark subprocesses",
    )
    return p


_TS_PREFIX_RE = re.compile(r"^\d{8}_\d{4}_")


def _glob_bench_csvs(out_dir: Path, prefix: str, exclude_prefix: str | None = None) -> list[Path]:
    """Find timestamped (YYYYMMDD_HHMM_<prefix>*.csv) and legacy (<prefix>*.csv) files in out_dir."""
    out: list[Path] = []
    for p in sorted(out_dir.glob("*.csv")):
        stem = _TS_PREFIX_RE.sub("", p.name)
        if not stem.startswith(prefix):
            continue
        if exclude_prefix and stem.startswith(exclude_prefix):
            continue
        out.append(p)
    return out


def _resolve_backend_csv_path(
    out_dir: Path,
    prefix: str,
    backend_key: str,
    commit: str,
    ts_override: str | None,
) -> Path:
    """Return existing timestamped/legacy CSV for (prefix, backend, commit) or a new timestamped path."""
    suffix = f"{prefix}{backend_key}_{commit}.csv"
    matches = [p for p in sorted(out_dir.glob("*.csv")) if _TS_PREFIX_RE.sub("", p.name) == suffix]
    if matches:
        return matches[-1]
    ts = ts_override or find_git_commit_timestamp(commit)
    return out_dir / f"{ts}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    _WRITTEN_FILES.clear()
    ts_commit: str | None = None
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    if not args.enable_lfmolith and not args.lfmolith_mtp and not args.lfmolith_dspark:
        args.lfmolith = None

    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pp_rows_all: list[PpRow] = []
    tg_rows_all: list[TgTraceRow] = []
    tg_summaries_all: list[TgSummaryRow] = []

    pp_depths_raw = args.pp_depths if args.pp_depths is not None else ("0,512,1024" if args.pp_depth_sweep else "0")
    pp_depths = parse_int_list(pp_depths_raw, "--pp-depths")
    tg_prefix = "tg_" if args.tg_tokens == 4096 else f"tg{args.tg_tokens}_"
    tg_sum_prefix = "tg_summary_" if args.tg_tokens == 4096 else f"tg{args.tg_tokens}_summary_"

    if args.plot_only:
        has_explicit_csv = bool(args.csv_pp or args.csv_tg)
        pp_csvs = (
            list(args.csv_pp)
            if args.csv_pp
            else ([] if (has_explicit_csv or not args.pp) else _glob_bench_csvs(out_dir, "pp_"))
        )
        tg_csvs = (
            list(args.csv_tg)
            if args.csv_tg
            else ([] if has_explicit_csv else _glob_bench_csvs(out_dir, tg_prefix, exclude_prefix=tg_sum_prefix))
        )
        if args.csv_tg:
            sum_csvs = [
                cand
                for p in tg_csvs
                for cand in (
                    p.with_name(re.sub(r"^((?:\d{8}_\d{4}_)?tg\d*_)", lambda m: f"{m.group(1)}summary_", p.name)),
                )
                if cand != p and cand.is_file()
            ]
        else:
            sum_csvs = [] if has_explicit_csv else _glob_bench_csvs(out_dir, tg_sum_prefix)
        if not pp_csvs and not tg_csvs:
            raise SystemExit(f"error: no pp_*.csv or {tg_prefix}*.csv files found in {out_dir}")
        LOG.info("Plot-only mode: loading %d PP CSV(s) and %d TG CSV(s)", len(pp_csvs), len(tg_csvs))
        models = [parse_model_spec(raw) for raw in args.models] if args.models else []
        aliases = build_model_alias_map(models)
        pp_rows_all, _ = dedup_pp_rows(read_pp_csvs(pp_csvs), aliases)
        pp_rows_all = [r for r in pp_rows_all if r.depth in set(pp_depths)]
        tg_rows_all, _ = dedup_tg_trace_rows(read_tg_trace_csvs(tg_csvs), aliases)
        tg_summaries_all, _ = dedup_tg_summary_rows(read_tg_summary_csvs(sum_csvs), aliases)
        if models:
            wanted_files = {m.filename for m in models}
            pp_rows_all = [r for r in pp_rows_all if r.model_file in wanted_files]
            tg_rows_all = [r for r in tg_rows_all if r.model_file in wanted_files]
            tg_summaries_all = [s for s in tg_summaries_all if s.model_file in wanted_files]
        ts_prefix, snap_tag = _resolve_plot_snap_tag(pp_rows_all, tg_rows_all, out_dir)
        if args.timestamp:
            ts_prefix = args.timestamp
    else:
        if not args.models:
            raise SystemExit("error: at least one --model PATH is required (no default model directory is assumed)")
        models = [parse_model_spec(raw) for raw in args.models]
        for m in models:
            if not m.path.is_file():
                raise SystemExit(f"error: model file not found: {m.path}")
        aliases = build_model_alias_map(models)

        pp_sizes = parse_int_list(args.pp_sizes, "--pp-sizes")
        backends = resolve_backends(args)
        server_ctx = max(args.ctx, args.tg_tokens + 768)

        LOG.info("Output directory: %s (cache=%s)", out_dir, "on" if args.cache else "off")
        for b in backends:
            LOG.info("Backend %-13s commit=%-8s bench=%s", b.key, b.commit, b.bench_bin)
        for m in models:
            LOG.info("Model   %-24s file=%s", m.label, m.path)

        pp_cells_per_pair = (len(pp_sizes) * len(pp_depths)) if args.pp else 0
        tg_steps_per_pair = 1 if args.tg_tokens > 0 else 0
        total_overall_steps = sum(
            len(models) * ((pp_cells_per_pair if not b.key.endswith(("-mtp", "-dspark")) else 0) + tg_steps_per_pair)
            for b in backends
        )

        pp_by_backend: dict[str, list[PpRow]] = {}
        tg_by_backend: dict[str, list[TgTraceRow]] = {}
        tg_sum_by_backend: dict[str, list[TgSummaryRow]] = {}
        csv_paths_by_backend: dict[str, tuple[Path, Path, Path]] = {}

        for b in backends:
            pp_path = _resolve_backend_csv_path(out_dir, "pp_", b.key, b.commit, args.timestamp)
            tg_path = _resolve_backend_csv_path(out_dir, tg_prefix, b.key, b.commit, args.timestamp)
            sum_path = _resolve_backend_csv_path(out_dir, tg_sum_prefix, b.key, b.commit, args.timestamp)
            csv_paths_by_backend[b.key] = (pp_path, tg_path, sum_path)

            raw_pp = read_pp_csvs([pp_path]) if (args.pp and not b.key.endswith(("-mtp", "-dspark")) and pp_path.is_file()) else []
            raw_tg = read_tg_trace_csvs([tg_path]) if tg_path.is_file() else []
            raw_sum = read_tg_summary_csvs([sum_path]) if sum_path.is_file() else []

            dedup_pp, pp_chg = dedup_pp_rows(raw_pp, aliases)
            dedup_tg, tg_chg = dedup_tg_trace_rows(raw_tg, aliases)
            dedup_sum, sum_chg = dedup_tg_summary_rows(raw_sum, aliases)

            if pp_chg and dedup_pp:
                write_pp_csv(pp_path, dedup_pp)
            if tg_chg and dedup_tg:
                write_tg_trace_csv(tg_path, dedup_tg)
            if sum_chg and dedup_sum:
                write_tg_summary_csv(sum_path, dedup_sum)

            pp_by_backend[b.key] = dedup_pp
            tg_by_backend[b.key] = dedup_tg
            tg_sum_by_backend[b.key] = dedup_sum

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=28),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=CONSOLE,
        )

        with progress:
            overall_task = progress.add_task("[bold]Total benchmark suite[/bold]", total=total_overall_steps)
            stage_task = progress.add_task("Idle", total=1)

            for b in backends:
                pp_path, tg_path, sum_path = csv_paths_by_backend[b.key]

                for m in models:
                    LOG.info("=== Benchmarking %s (%s) on %s ===", b.display_name, b.commit, m.label)
                    if args.pp and not b.key.endswith(("-mtp", "-dspark")):
                        progress.reset(stage_task, total=pp_cells_per_pair, description=f"[cyan]{b.key}[/cyan] PP sweep: {m.label}")

                        existing_pp_keys = {
                            (r.backend, r.commit, r.model_file, r.pp_size, r.depth, r.reps)
                            for r in pp_by_backend[b.key]
                        }
                        all_pairs = [(p_sz, d_v) for d_v in pp_depths for p_sz in pp_sizes]
                        if args.cache:
                            missing_pairs = [
                                (p_sz, d_v)
                                for (p_sz, d_v) in all_pairs
                                if (b.key, b.commit, m.filename, p_sz, d_v, args.reps) not in existing_pp_keys
                            ]
                        else:
                            missing_pairs = list(all_pairs)

                        cached_pp_cnt = len(all_pairs) - len(missing_pairs)
                        if cached_pp_cnt > 0:
                            LOG.info(
                                "  pp cache hit | %-12s | %-24s | %d/%d matrix cells already cached",
                                b.key,
                                m.label,
                                cached_pp_cnt,
                                len(all_pairs),
                            )
                            progress.advance(stage_task, cached_pp_cnt)
                            progress.advance(overall_task, cached_pp_cnt)

                        if missing_pairs:
                            if b.key == "lfmolith":
                                new_pp = run_pp_lfmolith(
                                    b, m, missing_pairs, args.reps, args.threads, out_dir, progress, stage_task, overall_task
                                )
                            else:
                                new_pp = run_pp_llama_bench(
                                    b, m, missing_pairs, args.reps, args.threads, out_dir, progress, stage_task, overall_task
                                )
                            pp_by_backend[b.key], _ = dedup_pp_rows(pp_by_backend[b.key] + new_pp, aliases)
                            write_pp_csv(pp_path, pp_by_backend[b.key])

                    if args.tg_tokens > 0:
                        progress.reset(
                            stage_task,
                            total=args.tg_tokens,
                            description=f"[cyan]{b.key}[/cyan] TG stream: {m.label}",
                        )
                        model_traces = [
                            r
                            for r in tg_by_backend[b.key]
                            if r.backend == b.key and r.commit == b.commit and r.model_file == m.filename
                        ]
                        cached_sum = next(
                            (
                                s
                                for s in tg_sum_by_backend[b.key]
                                if s.backend == b.key
                                and s.commit == b.commit
                                and s.model_file == m.filename
                                and model_traces
                                and (
                                    (s.tg_target == args.tg_tokens and s.ctx_size == server_ctx and s.think == args.think)
                                    or (s.tg_target == 0 and s.gen_tokens >= int(args.tg_tokens * 0.9))
                                )
                            ),
                            None,
                        )
                        if args.cache and cached_sum is not None:
                            LOG.info(
                                "  tg cache hit | %-12s | %-24s | %d gen tokens (tg=%.2f tok/s)",
                                b.key,
                                m.label,
                                cached_sum.gen_tokens,
                                cached_sum.tg_tps,
                            )
                            progress.advance(stage_task, args.tg_tokens)
                            progress.advance(overall_task, 1)
                        else:
                            try:
                                tg_rows, tg_sum = run_tg_server_stream(
                                    backend=b,
                                    model=m,
                                    port=args.port,
                                    ctx_size=server_ctx,
                                    tg_target=args.tg_tokens,
                                    threads=args.threads,
                                    think=args.think,
                                    window=args.window,
                                    out_dir=out_dir,
                                    progress=progress,
                                    stage_task=stage_task,
                                    overall_task=overall_task,
                                )
                            except Exception as exc:
                                LOG.error(
                                    "  tg failed    | %-12s | %-24s | %s",
                                    b.key,
                                    m.label,
                                    exc,
                                )
                                progress.advance(stage_task, args.tg_tokens)
                                progress.advance(overall_task, 1)
                                tg_rows, tg_sum = [], None
                            if tg_sum is not None:
                                if not args.cache:
                                    tg_by_backend[b.key] = [
                                        r
                                        for r in tg_by_backend[b.key]
                                        if not (r.backend == b.key and r.commit == b.commit and r.model_file == m.filename)
                                    ]
                                    tg_sum_by_backend[b.key] = [
                                        s
                                        for s in tg_sum_by_backend[b.key]
                                        if not (
                                            s.backend == b.key
                                            and s.commit == b.commit
                                            and s.model_file == m.filename
                                            and s.tg_target in (0, args.tg_tokens)
                                        )
                                    ]
                                tg_by_backend[b.key], _ = dedup_tg_trace_rows(tg_by_backend[b.key] + tg_rows, aliases)
                                tg_sum_by_backend[b.key], _ = dedup_tg_summary_rows(
                                    tg_sum_by_backend[b.key] + [tg_sum], aliases
                                )
                                write_tg_trace_csv(tg_path, tg_by_backend[b.key])
                                write_tg_summary_csv(sum_path, tg_sum_by_backend[b.key])

        wanted_files = {m.filename for m in models}
        wanted_depths = set(pp_depths)
        for b in backends:
            pp_rows_all.extend(
                r for r in pp_by_backend[b.key] if r.model_file in wanted_files and r.depth in wanted_depths
            )
            if args.tg_tokens > 0:
                tg_rows_all.extend(r for r in tg_by_backend[b.key] if r.model_file in wanted_files)
                tg_summaries_all.extend(
                    s
                    for s in tg_sum_by_backend[b.key]
                    if s.model_file in wanted_files
                    and (s.tg_target in (0, args.tg_tokens))
                )

        ts_commit = next((b.commit for b in backends if b.key == "lfmolith"), backends[0].commit if backends else None)
        ts_prefix = find_git_commit_timestamp(ts_commit)
        snap_tag = "_".join(f"{b.key}-{b.commit}" for b in backends)

    print_summary_table(pp_rows_all, tg_summaries_all)

    if pp_rows_all:
        depths_present = sorted({r.depth for r in pp_rows_all})
        if len(depths_present) > 1:
            pp_suffix = "_depths"
        elif len(depths_present) == 1 and depths_present[0] != 0:
            pp_suffix = f"_d{depths_present[0]}"
        else:
            pp_suffix = ""
        pp_chart = build_pp_chart(pp_rows_all)
        render_chart(pp_chart, out_dir / f"{ts_prefix}_pp_compare_{snap_tag}{pp_suffix}.png")
    if tg_rows_all:
        if args.tg_per_model_plots:
            for model_name in dict.fromkeys(r.model for r in tg_rows_all):
                m_rows = [r for r in tg_rows_all if r.model == model_name]
                safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
                m_chart = build_tg_per_model_chart(
                    model_name, m_rows, args.tg_tokens, tg_summaries=tg_summaries_all
                )
                render_chart(m_chart, out_dir / f"{ts_prefix}_tg{args.tg_tokens}_compare_{safe_model}_{snap_tag}.png")
        else:
            tg_chart = build_tg_chart(tg_rows_all, tg_summaries=tg_summaries_all)
            tg_name = (
                f"{ts_prefix}_tg_compare_{snap_tag}.png"
                if args.tg_tokens == 4096
                else f"{ts_prefix}_tg{args.tg_tokens}_compare_{snap_tag}.png"
            )
            render_chart(tg_chart, out_dir / tg_name)

    if args.commit and _WRITTEN_FILES:
        tag_label = ts_commit or snap_tag
        new_commit = _git_commit_written(_WRITTEN_FILES, f"bench: record benchmark results for {tag_label}")
        if new_commit:
            LOG.info("Committed benchmark artifacts -> %s", new_commit)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
