#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26.0",
#     "rich>=13.7.0",
# ]
# ///
"""
Uniform 128-token logit parity matrix for xellm vs llama.cpp SYCL/CPU.

For each benchmarked model, dumps full-vocabulary float32 logits over the
exact same 128 teacher-forced token IDs across 4 paths:
  1. xellm_gpu    : xellm logits --gpu (default XMX/ngen PP)
  2. xellm_cpu_tg : xellm logits --no-gpu --batch 1 (CPU token-gen path)
  3. llama_sycl   : llama.cpp SYCL (--ngl 999)
  4. llama_cpu    : llama.cpp CPU  (--ngl 0)

Reports min_cos, mean_cos, and greedy (temperature 0) argmax mismatches across
all 128 positions for internal and cross-engine pairs.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

CONSOLE = Console(width=160)
REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = Path("/tmp/xellm-bench.lock")
ORACLE_CACHE = Path("/tmp/xellm_sycl_oracle_cache")
ONEAPI_SETVARS = Path("/opt/intel/oneapi/setvars.sh")

SYCL_MAIN = Path.home() / "Develop/Repos/llama.cpp-main/build-sycl-full"
SYCL_PRISM = Path.home() / "Develop/Repos/llama.cpp-prism/build-sycl-full"

FIXED_PROMPT = (
    "Modern inference engines on integrated GPUs balance memory bandwidth, compute "
    "throughput, and numerical accuracy across prompt processing and token generation. "
    "During prompt processing, large matrix multiplications benefit from systolic array "
    "acceleration using half-precision or quantized operands. During autoregressive "
    "decoding, each token is memory-bandwidth bound, so reading weights directly from "
    "unified memory on the CPU with vectorized dot products avoids launch overhead and "
    "keeps latency low. Verifying both paths against an independent reference implementation "
    "ensures that kernel optimizations preserve model predictions. Feeding identical token "
    "sequences to every backend isolates numerical differences from tokenizer drift and "
    "makes cosine similarity and greedy argmax agreement directly comparable across models. "
    "In practice, minor rounding differences from accumulation order or reduced-precision "
    "scales can appear between backends, especially near tied token probabilities, while "
    "the overall probability distribution remains tightly aligned. Reporting the worst-case "
    "cosine similarity alongside top-1 agreement over a hundred twenty-eight positions gives "
    "a clear, reproducible picture of end-to-end numerical parity for every architecture."
)


@dataclass(frozen=True)
class ModelEntry:
    label: str
    path: Path
    sycl_build: Path


DEFAULT_MODELS: list[ModelEntry] = [
    ModelEntry(
        "LFM3-1.7B (QAD-Q4_0)",
        Path.home() / ".local/run/hf-models/liquidai-lfm3-1.7b-gguf/LFM3-1.7B-QAD-Q4_0.gguf",
        SYCL_MAIN,
    ),
    ModelEntry(
        "Qwen3.5-9B (Q4_0)",
        Path.home() / ".local/run/hf-models/unsloth-qwen3.5-9b-mtp-gguf/Qwen3.5-9B-Q4_0.gguf",
        SYCL_MAIN,
    ),
    ModelEntry(
        "Gemma-4-12B (UD-Q4_K_XL)",
        Path.home() / ".local/run/hf-models/unsloth-gemma-4-12b-it-qat-gguf/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",
        SYCL_MAIN,
    ),
    ModelEntry(
        "Bonsai-2.5-27B (PTQ1_0)",
        Path.home() / ".local/run/hf-models/prism-ml-ternary-bonsai-2.5-27b-gguf/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
        SYCL_PRISM,
    ),
    ModelEntry(
        "Inkling-2-Mini (UD-Q4_K_XL)",
        Path.home() / ".local/run/hf-models/unsloth-inkling-2-mini-gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf",
        SYCL_MAIN,
    ),
    ModelEntry(
        "Qwen4-35B-A3B (UD-IQ4_XS)",
        Path.home() / ".local/run/hf-models/unsloth-qwen4-35b-a3b-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        SYCL_MAIN,
    ),
]

PAIRS = [
    ("xellm_internal", "xellm_gpu", "xellm_cpu_tg"),
    ("llama_internal", "llama_sycl", "llama_cpu"),
    ("cross_cpu_tg_vs_sycl", "xellm_cpu_tg", "llama_sycl"),
    ("cross_gpu_vs_sycl", "xellm_gpu", "llama_sycl"),
    ("cross_cpu_vs_cpu", "xellm_cpu_tg", "llama_cpu"),
]


@contextmanager
def bench_lock():
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_oneapi_env(setvars_path: Path, base_env: dict[str, str]) -> dict[str, str]:
    if not setvars_path.is_file():
        CONSOLE.print(f"[yellow]warn:[/] {setvars_path} not found; using current env")
        return dict(base_env)
    cmd = ["bash", "-c", 'set +u; source "$1" --force >/dev/null 2>&1; env -0', "_", str(setvars_path)]
    raw = subprocess.check_output(cmd, env=base_env)
    env: dict[str, str] = {}
    for entry in raw.split(b"\0"):
        if b"=" in entry:
            k, v = entry.split(b"=", 1)
            env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    return env


def resolve_llama_src(build_dir: Path) -> Path:
    cmake_cache = build_dir / "CMakeCache.txt"
    if cmake_cache.is_file():
        for line in cmake_cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(("CMAKE_HOME_DIRECTORY:INTERNAL=", "CMAKE_HOME_DIRECTORY:STATIC=")):
                return Path(line.split("=", 1)[1].strip())
    return build_dir.parent


def build_sycl_oracle(build_dir: Path, env: dict[str, str]) -> tuple[Path, Path]:
    bin_dir = build_dir / "bin"
    src_dir = resolve_llama_src(build_dir)
    src_c = REPO_ROOT / "tools" / "sycl_oracle.c"
    key = hashlib.sha256(f"{src_c.read_bytes()}|{bin_dir}|{src_dir}".encode()).hexdigest()[:12]
    out_bin = ORACLE_CACHE / f"sycl_oracle_{key}"
    if out_bin.is_file():
        return out_bin, bin_dir
    ORACLE_CACHE.mkdir(parents=True, exist_ok=True)
    cmd = [
        "cc",
        "-O2",
        "-std=c11",
        f"-I{src_dir / 'include'}",
        f"-I{src_dir / 'ggml' / 'include'}",
        str(src_c),
        f"-L{bin_dir}",
        f"-Wl,-rpath,{bin_dir}",
        "-lllama",
        "-lggml",
        "-lggml-base",
        "-lm",
        "-lpthread",
        "-o",
        str(out_bin),
    ]
    CONSOLE.print(f"[cyan]Building sycl_oracle[/] for {build_dir.parent.name} -> {out_bin.name}")
    subprocess.run(cmd, env=env, check=True)
    return out_bin, bin_dir


def read_logits_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"XELLMLG1":
            raise ValueError(f"bad magic {magic!r} in {path}")
        n_pos, n_vocab, _n_prompt_out, _n_gen = struct.unpack("<4i", f.read(16))
        ids = np.frombuffer(f.read(n_pos * 4), dtype=np.int32).copy()
        logits = np.frombuffer(f.read(n_pos * n_vocab * 4), dtype=np.float32).reshape(n_pos, n_vocab).copy()
    return ids, logits


def compare_arrays(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int, int]:
    """Return (min_cos, mean_cos, argmax_mismatches, n_pos)."""
    n_pos = a.shape[0]
    if b.shape[0] != n_pos or a.shape[1] != b.shape[1]:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    cos_vals = np.empty(n_pos, dtype=np.float64)
    mismatches = 0
    for i in range(n_pos):
        va = a[i].astype(np.float64, copy=False)
        vb = b[i].astype(np.float64, copy=False)
        na = np.linalg.norm(va)
        nb = np.linalg.norm(vb)
        cos_vals[i] = float(np.dot(va, vb) / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0
        if int(np.argmax(va)) != int(np.argmax(vb)):
            mismatches += 1
    return float(np.min(cos_vals)), float(np.mean(cos_vals)), mismatches, n_pos


def run_cmd(cmd: list[str], env: dict[str, str], label: str) -> float:
    t0 = time.monotonic()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        CONSOLE.print(f"[red]FAILED {label}[/] (rc={res.returncode})")
        if res.stdout:
            CONSOLE.print(res.stdout[-1000:])
        if res.stderr:
            CONSOLE.print(res.stderr[-1500:])
        raise RuntimeError(f"{label} failed with rc={res.returncode}")
    CONSOLE.print(f"  [dim]{label}: {dt:.1f}s[/]")
    return dt


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stat_sig(path: Path) -> str:
    st = path.stat()
    return f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def cache_key_for_run(
    mode: str,
    model_path: Path,
    tok_ids: list[int],
    ctx: int,
    bin_sig: str,
) -> str:
    payload = json.dumps(
        {
            "mode": mode,
            "model": stat_sig(model_path),
            "tok_ids": tok_ids,
            "ctx": ctx,
            "bin": bin_sig,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def run_cached(
    cache_path: Path,
    no_cache: bool,
    cmd_builder,
    env: dict[str, str],
    label: str,
) -> float:
    if not no_cache and cache_path.is_file() and cache_path.stat().st_size > 24:
        CONSOLE.print(f"  [dim]{label}: cached ({cache_path.name})[/]")
        return 0.0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".bin.tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        dt = run_cmd(cmd_builder(tmp_path), env, label)
        os.replace(tmp_path, cache_path)
        return dt
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tok", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--only", action="append", default=[], help="Substring filter for model label")
    ap.add_argument("--fp16", action="store_true", help="Pass --fp16 (unquantized float activations) to xellm_cpu_tg")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/xellm_logit_matrix_cache"))
    ap.add_argument("--no-cache", action="store_true", help="Force recomputation and overwrite cached CSV rows and logit dumps")
    args = ap.parse_args()

    if args.out_csv is None:
        args.out_csv = REPO_ROOT / (
            f"docs/bench/logit_parity_{args.n_tok}_fp16.csv"
            if args.fp16
            else f"docs/bench/logit_parity_{args.n_tok}.csv"
        )

    xellm_bin = REPO_ROOT / "bin/xellm"
    if not xellm_bin.is_file():
        raise SystemExit(f"error: {xellm_bin} not found")

    models = DEFAULT_MODELS
    if args.only:
        models = [m for m in models if any(s.lower() in m.label.lower() for s in args.only)]
    for m in models:
        if not m.path.is_file():
            raise SystemExit(f"error: model not found: {m.path}")
        if not (m.sycl_build / "bin/libllama.so").is_file():
            raise SystemExit(f"error: SYCL build missing libllama.so: {m.sycl_build}")

    env = load_oneapi_env(ONEAPI_SETVARS, os.environ.copy())
    env.setdefault("OMP_NUM_THREADS", "8")
    xellm_sha = file_sha256(xellm_bin)

    oracles: dict[Path, tuple[Path, Path, str]] = {}
    for b in {m.sycl_build for m in models}:
        ob, bd = build_sycl_oracle(b, env)
        oracles[b] = (ob, bd, f"{ob.resolve()}|{stat_sig(bd / 'libllama.so')}")

    expected_pairs = {p[0] for p in PAIRS}
    cached_by_model: dict[str, dict[str, dict[str, object]]] = {}
    if not args.no_cache and args.out_csv.is_file():
        with open(args.out_csv, "r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    n_tok_val = int(r["n_tok"])
                except (KeyError, ValueError):
                    continue
                if n_tok_val == args.n_tok:
                    cached_by_model.setdefault(r["model"], {})[r["pair"]] = r

    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="xellm_logit_matrix_") as td_str:
        td = Path(td_str)
        prompt_file = td / "prompt.txt"
        prompt_file.write_text(FIXED_PROMPT, encoding="utf-8")

        with bench_lock():
            for m in models:
                CONSOLE.print(f"\n[bold cyan]==> {m.label}[/]")
                cached_pairs = cached_by_model.get(m.label, {})
                if expected_pairs.issubset(cached_pairs.keys()):
                    CONSOLE.print(f"  [dim]cached in {args.out_csv}[/]")
                    for pair_name, _a_key, _b_key in PAIRS:
                        r = cached_pairs[pair_name]
                        rows.append({
                            "model": m.label,
                            "pair": pair_name,
                            "n_tok": int(r["n_tok"]),
                            "min_cos": r["min_cos"],
                            "mean_cos": r["mean_cos"],
                            "argmax_mismatches": int(r["argmax_mismatches"]),
                            "argmax_total": int(r["argmax_total"]),
                        })
                        CONSOLE.print(
                            f"    {pair_name:22s}  min_cos={r['min_cos']}  mean_cos={r['mean_cos']}  argmax={r['argmax_mismatches']}/{r['argmax_total']}"
                        )
                    continue
                tok_res = subprocess.run(
                    [str(xellm_bin), "logits", str(m.path), "--prompt-file", str(prompt_file), "--dump-tokens"],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=True,
                )
                parsed_tok = json.loads(tok_res.stdout.strip())
                tok_ids = parsed_tok["tokens"] if isinstance(parsed_tok, dict) else parsed_tok
                if len(tok_ids) < args.n_tok:
                    raise RuntimeError(f"{m.label}: prompt tokenized to only {len(tok_ids)} < {args.n_tok} tokens")
                tok_ids = tok_ids[: args.n_tok]
                ids_file = td / "ids.txt"
                ids_file.write_text(",".join(str(x) for x in tok_ids), encoding="utf-8")

                oracle_bin, bin_dir, oracle_sig = oracles[m.sycl_build]
                cpu_tg_mode = "xellm_cpu_tg_fp16" if args.fp16 else "xellm_cpu_tg"
                paths = {
                    "xellm_gpu": args.cache_dir / f"{cache_key_for_run('xellm_gpu', m.path, tok_ids, args.ctx, xellm_sha)}.bin",
                    "xellm_cpu_tg": args.cache_dir / f"{cache_key_for_run(cpu_tg_mode, m.path, tok_ids, args.ctx, xellm_sha)}.bin",
                    "llama_sycl": args.cache_dir / f"{cache_key_for_run('llama_sycl', m.path, tok_ids, args.ctx, oracle_sig)}.bin",
                    "llama_cpu": args.cache_dir / f"{cache_key_for_run('llama_cpu_tg', m.path, tok_ids, args.ctx, oracle_sig)}.bin",
                }

                run_cached(
                    paths["xellm_gpu"],
                    args.no_cache,
                    lambda out_p: [
                        str(xellm_bin), "logits", str(m.path), "--ids-file", str(ids_file),
                        "--all-pos", "--gen", "0", "--gpu", "--ctx", str(args.ctx), "-o", str(out_p),
                    ],
                    env,
                    "xellm_gpu",
                )
                run_cached(
                    paths["xellm_cpu_tg"],
                    args.no_cache,
                    lambda out_p: [
                        str(xellm_bin), "logits", str(m.path), "--ids-file", str(ids_file),
                        "--all-pos", "--gen", "0", "--no-gpu", "--batch", "1", "--ctx", str(args.ctx),
                        *(["--fp16"] if args.fp16 else []),
                        "-o", str(out_p),
                    ],
                    env,
                    "xellm_cpu_tg (--fp16)" if args.fp16 else "xellm_cpu_tg",
                )
                run_cached(
                    paths["llama_sycl"],
                    args.no_cache,
                    lambda out_p: [
                        str(oracle_bin), str(m.path), "--ids-file", str(ids_file),
                        "--all-pos", "--gen", "0", "--ngl", "999", "--ctx", str(args.ctx),
                        "--backend-dir", str(bin_dir), "-o", str(out_p),
                    ],
                    env,
                    "llama_sycl",
                )
                run_cached(
                    paths["llama_cpu"],
                    args.no_cache,
                    lambda out_p: [
                        str(oracle_bin), str(m.path), "--ids-file", str(ids_file),
                        "--all-pos", "--gen", "0", "--ngl", "0", "--chunk-size", "1", "--ctx", str(args.ctx),
                        "--backend-dir", str(bin_dir), "-o", str(out_p),
                    ],
                    env,
                    "llama_cpu_tg",
                )

                arrays: dict[str, np.ndarray] = {}
                for key, p in paths.items():
                    ids_out, logits = read_logits_bin(p)
                    if not np.array_equal(ids_out, np.asarray(tok_ids, dtype=np.int32)):
                        raise RuntimeError(f"{m.label} {key}: output token IDs differ from input")
                    arrays[key] = logits

                for pair_name, a_key, b_key in PAIRS:
                    min_cos, mean_cos, mm, n_pos = compare_arrays(arrays[a_key], arrays[b_key])
                    rows.append({
                        "model": m.label,
                        "pair": pair_name,
                        "n_tok": n_pos,
                        "min_cos": f"{min_cos:.6f}",
                        "mean_cos": f"{mean_cos:.6f}",
                        "argmax_mismatches": mm,
                        "argmax_total": n_pos,
                    })
                    CONSOLE.print(
                        f"    {pair_name:22s}  min_cos={min_cos:.6f}  mean_cos={mean_cos:.6f}  argmax={mm}/{n_pos}"
                    )
                arrays.clear()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["model", "pair", "n_tok", "min_cos", "mean_cos", "argmax_mismatches", "argmax_total"],
        )
        w.writeheader()
        w.writerows(rows)

    tbl = Table(title=f"Logit Parity Matrix ({args.n_tok} tokens, temperature 0)")
    tbl.add_column("Model", no_wrap=True)
    tbl.add_column("xellm GPU vs CPU TG", justify="right", no_wrap=True)
    tbl.add_column("llama.cpp SYCL vs CPU TG", justify="right", no_wrap=True)
    tbl.add_column("xellm CPU TG vs SYCL", justify="right", no_wrap=True)
    tbl.add_column("xellm GPU vs SYCL", justify="right", no_wrap=True)
    tbl.add_column("xellm CPU TG vs llama CPU TG", justify="right", no_wrap=True)

    by_model: dict[str, dict[str, dict[str, object]]] = {}
    for r in rows:
        by_model.setdefault(str(r["model"]), {})[str(r["pair"])] = r

    def fmt(r: dict[str, object]) -> str:
        return f"{r['min_cos']} ({r['argmax_mismatches']}/{r['argmax_total']})"

    for m in models:
        d = by_model[m.label]
        tbl.add_row(
            m.label,
            fmt(d["xellm_internal"]),
            fmt(d["llama_internal"]),
            fmt(d["cross_cpu_tg_vs_sycl"]),
            fmt(d["cross_gpu_vs_sycl"]),
            fmt(d["cross_cpu_vs_cpu"]),
        )
    CONSOLE.print()
    CONSOLE.print(tbl)
    CONSOLE.print(f"[green]Wrote[/] {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
