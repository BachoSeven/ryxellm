#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=5.4.0",
#     "numpy>=1.26.0",
#     "rich>=13.7.0",
#     "vl-convert-python>=1.7.0",
# ]
# ///
"""
llama.cpp SYCL oracle logits verification & gcov coverage harness for lfmolith.

Separates tokenization parity (--dump-tokens) from numerical logit parity
(feeding identical token IDs to both lfmolith and llama.cpp SYCL across every
prompt and greedy-decode position), computes KL, cosine, rel-RMS, max abs diff,
teacher-forced NLL delta, Top-1/5/20 overlap, optionally calibrates SYCL-vs-CPU
noise, collects gcov line/branch coverage, renders Altair PNG plots, and can
update an annotated git tag `verified` when all gates pass.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

CONSOLE = Console(width=160)
REPO_ROOT = Path(__file__).resolve().parent.parent

alt.theme.enable("default")

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
FONT_MONO = "Iosevka, JetBrains Mono, Fira Code, ui-monospace, monospace"


@dataclass(frozen=True)
class ModelSpec:
    label: str
    path: Path
    arch: str


def git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=7", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def git_is_clean() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
        ).strip()
        return out == ""
    except Exception:
        return False


def git_dirty_paths_outside(allowed: list[Path]) -> list[str]:
    """Return repo-relative dirty/untracked paths not in `allowed`."""
    allowed_rel: set[str] = set()
    for p in allowed:
        try:
            allowed_rel.add(p.resolve().relative_to(REPO_ROOT.resolve()).as_posix())
        except ValueError:
            pass
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
        )
    except Exception:
        return ["<git status failed>"]
    other: list[str] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        rel = rel.strip('"')
        if rel not in allowed_rel:
            other.append(rel)
    return other


def git_commit_paths(paths: list[Path], subject: str, body_lines: list[str] | None = None) -> str | None:
    """Stage `paths` inside REPO_ROOT and create a commit; returns new short commit hash or None."""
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
    diff_rc = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO_ROOT).returncode
    if diff_rc == 0:
        return git_short_commit()
    msg = subject if not body_lines else subject + "\n\n" + "\n".join(body_lines)
    subprocess.run(["git", "commit", "-m", msg], cwd=REPO_ROOT, check=True)
    return git_short_commit()


def load_oneapi_env(setvars_path: Path, base_env: dict[str, str]) -> dict[str, str]:
    if not setvars_path.is_file():
        CONSOLE.print(f"[yellow]warn:[/] oneAPI setvars not found at {setvars_path}; continuing with current env")
        return dict(base_env)
    cmd = ["bash", "-c", 'set +u; source "$1" --force >/dev/null 2>&1; env -0', "_", str(setvars_path)]
    raw = subprocess.check_output(cmd, env=base_env)
    env: dict[str, str] = {}
    for entry in raw.split(b"\0"):
        if b"=" in entry:
            k, v = entry.split(b"=", 1)
            env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    return env


def resolve_sycl_paths(sycl_arg: Path, llama_src_arg: Path | None) -> tuple[Path, Path, Path]:
    """Return (sycl_build_dir, sycl_bin_dir, llama_src_dir)."""
    p = sycl_arg.expanduser().resolve()
    if p.is_file():
        p = p.parent
    if (p / "libllama.so").exists() and p.name == "bin":
        bin_dir = p
        build_dir = p.parent
    elif (p / "bin" / "libllama.so").exists():
        build_dir = p
        bin_dir = p / "bin"
    else:
        raise SystemExit(f"error: could not locate bin/libllama.so under --sycl '{sycl_arg}'")

    src_dir: Path | None = None
    if llama_src_arg:
        src_dir = llama_src_arg.expanduser().resolve()
    else:
        cmake_cache = build_dir / "CMakeCache.txt"
        if cmake_cache.is_file():
            for line in cmake_cache.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL=") or line.startswith("CMAKE_HOME_DIRECTORY:STATIC="):
                    src_dir = Path(line.split("=", 1)[1].strip())
                    break
        if src_dir is None and (build_dir.parent / "include" / "llama.h").is_file():
            src_dir = build_dir.parent

    if not src_dir or not (src_dir / "include" / "llama.h").is_file():
        raise SystemExit(
            f"error: could not locate include/llama.h for --sycl '{sycl_arg}'; pass --llama-src PATH"
        )
    return build_dir, bin_dir, src_dir


def build_sycl_oracle(
    sycl_bin_dir: Path, llama_src_dir: Path, cache_dir: Path, env: dict[str, str]
) -> Path:
    src_c = REPO_ROOT / "tools" / "sycl_oracle.c"
    key = hashlib.sha256(
        f"{src_c.read_bytes()}|{sycl_bin_dir}|{llama_src_dir}".encode()
    ).hexdigest()[:12]
    out_bin = cache_dir / f"sycl_oracle_{key}"
    if out_bin.is_file():
        return out_bin
    cache_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "cc",
        "-O2",
        "-std=c11",
        f"-I{llama_src_dir / 'include'}",
        f"-I{llama_src_dir / 'ggml' / 'include'}",
        str(src_c),
        f"-L{sycl_bin_dir}",
        f"-Wl,-rpath,{sycl_bin_dir}",
        "-lllama",
        "-lggml",
        "-lggml-base",
        "-lm",
        "-lpthread",
        "-o",
        str(out_bin),
    ]
    CONSOLE.print(f"[cyan]Building sycl_oracle helper[/] -> {out_bin.name}")
    subprocess.run(cmd, env=env, check=True)
    return out_bin


@contextmanager
def gpu_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def detect_model_arch(lfmolith_bin: Path, model_path: Path, env: dict[str, str]) -> str:
    res = subprocess.run(
        [str(lfmolith_bin), "info", str(model_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    m = re.search(r"arch=(\w+)", res.stdout)
    return m.group(1) if m else "lfm2"


def discover_default_models() -> list[Path]:
    candidates = [
        REPO_ROOT / "models/liquidai-lfm3-1.7b-gguf/LFM3-1.7B-QAD-Q4_0.gguf",
        Path.home() / ".local/run/hf-models/unsloth-qwen3.5-9b-mtp-gguf/Qwen3.5-9B-Q4_0.gguf",
        Path.home() / ".local/run/hf-models/unsloth-gemma-4-12b-it-qat-gguf/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",
        REPO_ROOT / "models/ggml-org-inkling-2-mini-gguf/Inkling-2-Mini-IQ4_NL.gguf",
    ]
    return [p for p in candidates if p.is_file()]


def parse_model_args(raw_models: list[str], lfmolith_bin: Path, env: dict[str, str]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    if not raw_models:
        paths = discover_default_models()
        if not paths:
            raise SystemExit("error: no -m/--model specified and no default GGUF models found")
        items = [(p.stem, p) for p in paths]
    else:
        items = []
        for raw in raw_models:
            if "=" in raw:
                lbl, p_str = raw.split("=", 1)
                items.append((lbl.strip(), Path(p_str).expanduser().resolve()))
            else:
                p = Path(raw).expanduser().resolve()
                items.append((p.stem, p))
    for lbl, p in items:
        if not p.is_file():
            raise SystemExit(f"error: model not found: {p}")
        arch = detect_model_arch(lfmolith_bin, p, env)
        specs.append(ModelSpec(label=lbl, path=p, arch=arch))
    return specs


# Conversation suites rendered per model architecture
READ_TOOLS_GEMMA4 = (
    '<|tool>declaration:read_file{description:<|"|>Read file contents with line range support.<|"|>,'
    'parameters:{properties:{end_line:{description:<|"|>1-based end line<|"|>,type:<|"|>INTEGER<|"|>},'
    'path:{description:<|"|>File path<|"|>,type:<|"|>STRING<|"|>},'
    'start_line:{description:<|"|>1-based start line<|"|>,type:<|"|>INTEGER<|"|>}},'
    'required:[<|"|>path<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>'
    '<|tool>declaration:glob_files{description:<|"|>Find files matching a glob pattern.<|"|>,'
    'parameters:{properties:{limit:{description:<|"|>Max files<|"|>,type:<|"|>INTEGER<|"|>},'
    'path:{description:<|"|>Base dir<|"|>,type:<|"|>STRING<|"|>},'
    'pattern:{description:<|"|>Glob pattern<|"|>,type:<|"|>STRING<|"|>}},'
    'required:[<|"|>pattern<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>'
    '<|tool>declaration:grep_files{description:<|"|>Search regex pattern across files.<|"|>,'
    'parameters:{properties:{path:{description:<|"|>Target path<|"|>,type:<|"|>STRING<|"|>},'
    'pattern:{description:<|"|>Regex pattern<|"|>,type:<|"|>STRING<|"|>}},'
    'required:[<|"|>pattern<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>'
)

READ_TOOLS_CHATML = (
    "You have access to the following tools: read_file(path, start_line, end_line), "
    "glob_files(pattern, path, limit), grep_files(pattern, path). "
    "Respond concisely and accurately based on tool outputs."
)


def build_suite_prompts(arch: str, suite_filter: str) -> list[tuple[str, str, int]]:
    """Return list of (case_name, prompt_text, gen_tokens)."""
    if arch == "gemma4":
        short_p = (
            "<|turn>system\n<|think|>\n"
            '<|tool>declaration:read_file{description:<|"|>Read file lines.<|"|>,'
            'parameters:{properties:{path:{description:<|"|>File path<|"|>,type:<|"|>STRING<|"|>}},'
            'required:[<|"|>path<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>\n'
            "<|turn>user\nWhat tools do you have and what is 19 * 23? Think briefly and answer.<turn|>\n"
            "<|turn>model\n<|channel>thought\n"
        )
        med_p = (
            "<|turn>system\n<|think|>\n"
            f"{READ_TOOLS_GEMMA4}<turn|>\n"
            "<|turn>user\nInspect src/engine.h around lfm_forward and check what batch size lfmolith uses.<turn|>\n"
            "<|turn>model\n<|channel>thought\nI should read src/engine.h first using read_file.<channel|>"
            '<|tool_call>call:read_file{end_line:60,path:<|"|>src/engine.h<|"|>,start_line:30}<tool_call|>'
            '<|tool_response>response:read_file{value:<|"|>35: /* Feeds n >= 1 tokens at current position. */\n'
            "42: int lfm_forward(lfm_session *s, const int32_t *tokens, int n, float *logits);\n"
            '49: int lfm_forward_spec(lfm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps);<|"|>}<tool_response|>'
            "<|channel>thought\nLet me also grep for engine_max_pow2_batch in src/engine.c to explain dynamic chunk sizing.<channel|>"
            '<|tool_call>call:grep_files{path:<|"|>src/engine.c<|"|>,pattern:<|"|>engine_max_pow2_batch<|"|>}<tool_call|>'
            '<|tool_response>response:grep_files{value:<|"|>src/engine.c:105: static int engine_max_pow2_batch(void)<|"|>}<tool_response|>'
            "<|channel>thought\nNow I have both the forward API and batch sizer. Let me summarize clearly.<channel|>"
            "In `src/engine.h`, `lfm_forward` feeds `n` tokens, and `lfm_forward_spec` outputs logits for every token. "
            "Dynamic power-of-2 batching is handled by `engine_max_pow2_batch`.<turn|>\n"
            "<|turn>user\nGreat. Now write a two-sentence summary explaining why feeding identical token IDs separates tokenizer parity from numerical logit drift.<turn|>\n"
            "<|turn>model\n<|channel>thought\n"
        )
    elif arch == "qwen35":
        short_p = (
            "<|im_start|>system\n"
            f"{READ_TOOLS_CHATML}<|im_end|>\n"
            "<|im_start|>user\nWhat tools do you have and what is 19 * 23? Answer concisely.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        med_p = (
            "<|im_start|>system\n"
            f"{READ_TOOLS_CHATML}<|im_end|>\n"
            "<|im_start|>user\nInspect src/engine.h around lfm_forward and check how multi-position logits work.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nLet me read src/engine.h lines 30-60.\n</think>\n"
            '<tool_call>\n<function=read_file>\n<parameter=path>src/engine.h</parameter>\n'
            '<parameter=start_line>30</parameter>\n<parameter=end_line>60</parameter>\n</function>\n</tool_call><|im_end|>\n'
            "<|im_start|>user\n<tool_response>\n"
            "35: /* Feeds n >= 1 tokens at current position. */\n"
            "42: int lfm_forward(lfm_session *s, const int32_t *tokens, int n, float *logits);\n"
            "49: int lfm_forward_spec(lfm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps);\n"
            "</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>\nLet me grep for all_logits in src/engine.c to verify how multi-position logits are routed.\n</think>\n"
            '<tool_call>\n<function=grep_files>\n<parameter=path>src/engine.c</parameter>\n<parameter=pattern>all_logits</parameter>\n</function>\n</tool_call><|im_end|>\n'
            "<|im_start|>user\n<tool_response>\nsrc/engine.c:1029: f.all_logits = (logits != NULL);\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>\nNow summarize.\n</think>\n"
            "`lfm_forward_spec` sets `f.all_logits = 1` when `logits != NULL`, writing all `n * n_vocab` floats.<|im_end|>\n"
            "<|im_start|>user\nSummarize in two sentences why comparing logits across all positions is stronger than checking only greedy argmax.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
    else:  # lfm2 / ChatML
        short_p = (
            "<|im_start|>system\n"
            f"{READ_TOOLS_CHATML}<|im_end|>\n"
            "<|im_start|>user\nWhat tools do you have and what is 19 * 23? Answer briefly.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        med_p = (
            "<|im_start|>system\n"
            f"{READ_TOOLS_CHATML}<|im_end|>\n"
            "<|im_start|>user\nCheck src/engine.h around lfm_forward and summarize how multi-position logits work.<|im_end|>\n"
            '<|im_start|>assistant\n<|tool_call_start|>[read_file(path="src/engine.h", start_line=30, end_line=60)]<|tool_call_end|><|im_end|>\n'
            "<|im_start|>tool\n"
            "35: /* Feeds n >= 1 tokens at current position. */\n"
            "42: int lfm_forward(lfm_session *s, const int32_t *tokens, int n, float *logits);\n"
            "49: int lfm_forward_spec(lfm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps);\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n`lfm_forward_spec` computes logits for all `n` tokens in a chunk when `logits != NULL`.<|im_end|>\n"
            "<|im_start|>user\nNow give a concise explanation of KL divergence between oracle logits and engine logits, plus why ShortConv state checkpoints matter when rewinding.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    cases: list[tuple[str, str, int]] = []
    if suite_filter in ("short", "all"):
        cases.append(("short", short_p, 8))
    if suite_filter in ("medium", "all"):
        # Pad medium prompt cleanly with varied domain turns if needed to reach ~500+ tokens
        filler = (
            " Additional context note: verify that SWA windows, RoPE frequencies, GDN decay rates, "
            "and FP16 KV caches stay numerically aligned across prefill chunk boundaries and single-token decode steps."
        )
        if arch == "gemma4":
            med_p = med_p.replace("Great. Now write", "Great." + filler * 6 + " Now write")
        elif arch == "qwen35":
            med_p = med_p.replace("Summarize in two", filler * 6 + " Summarize in two")
        else:
            med_p = med_p.replace("Now give a concise", filler * 8 + " Now give a concise")
        cases.append(("medium", med_p, 16))
    return cases


def read_logits_bin(path: Path) -> tuple[int, int, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"LFMXLOG1":
            raise ValueError(f"bad magic {magic!r} in {path}")
        n_pos, n_vocab, n_prompt_out, n_gen = struct.unpack("<4i", f.read(16))
        ids = np.frombuffer(f.read(n_pos * 4), dtype=np.int32).copy()
        logits = np.frombuffer(f.read(n_pos * n_vocab * 4), dtype=np.float32).reshape(n_pos, n_vocab).copy()
    return n_prompt_out, n_gen, ids, logits


def log_softmax_f64(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float64, copy=False)
    m = np.max(xf)
    shifted = xf - m
    return shifted - np.log(np.sum(np.exp(shifted)))


def fmt_dur(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, sec_i = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{sec_i:02d}s"
    if m > 0:
        return f"{m}m{sec_i:02d}s"
    return f"{sec:.1f}s"


def est_case_seconds(model_path: Path, prompt_chars: int, gen_toks: int, is_oracle: bool) -> float:
    gib = max(0.5, model_path.stat().st_size / (1024.0**3))
    approx_tok = max(64.0, prompt_chars / 3.5)
    work = gib * (approx_tok + 6.0 * gen_toks) / 400.0
    return max(2.0, work * (3.2 if is_oracle else 1.4))


def run_cmd_progress(
    cmd: list[str],
    *,
    cwd: Path | None,
    env: dict[str, str],
    desc: str,
    progress: Progress,
    overall_task: TaskID,
    step_task: TaskID,
    overall_units: float,
    est_sec: float,
    eta_state: dict[str, float],
    capture_stderr: bool = True,
) -> float:
    t0 = time.monotonic()
    progress.update(step_task, description=desc, total=max(est_sec, 0.5), completed=0.0)
    out_f = tempfile.TemporaryFile(mode="w+") if capture_stderr else None
    err_f = tempfile.TemporaryFile(mode="w+") if capture_stderr else None
    last_adv = 0.0
    out = ""
    err = ""
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=out_f,
            stderr=err_f,
            text=True,
        )
        while True:
            rc = proc.poll()
            elapsed = time.monotonic() - t0
            # Asymptotically approach 95% of est_sec while running, then finish cleanly at exit.
            target_step = min(est_sec * 0.95, elapsed) if elapsed < est_sec else est_sec * 0.95
            progress.update(step_task, completed=target_step, description=f"{desc} ({fmt_dur(elapsed)} / ~{fmt_dur(est_sec)})")
            if overall_units > 0:
                frac = min(0.95, elapsed / max(est_sec, 0.5))
                want_adv = overall_units * frac
                if want_adv > last_adv:
                    progress.advance(overall_task, want_adv - last_adv)
                    last_adv = want_adv
            if rc is not None:
                break
            time.sleep(0.25)

        if out_f is not None:
            out_f.seek(0)
            out = out_f.read()
        if err_f is not None:
            err_f.seek(0)
            err = err_f.read()
    finally:
        if out_f is not None:
            out_f.close()
        if err_f is not None:
            err_f.close()

    dt = time.monotonic() - t0
    if overall_units > last_adv:
        progress.advance(overall_task, overall_units - last_adv)
    progress.update(step_task, completed=progress.tasks[step_task].total or 1.0, description=f"{desc} ({fmt_dur(dt)})")
    eta_state["done_units"] = eta_state.get("done_units", 0.0) + overall_units
    eta_state["elapsed_work"] = eta_state.get("elapsed_work", 0.0) + dt

    if rc != 0:
        if err.strip():
            CONSOLE.print(f"[red]{err.strip()}[/]")
        if out.strip():
            CONSOLE.print(f"[dim]{out.strip()}[/]")
        raise subprocess.CalledProcessError(rc, cmd)
    if not CONSOLE.is_terminal:
        tot_u = max(eta_state.get("total_units", 1.0), 1e-6)
        done_u = max(eta_state["done_units"], 1e-6)
        rem_u = max(0.0, tot_u - done_u)
        rate = eta_state["elapsed_work"] / done_u
        tot_elapsed = time.monotonic() - eta_state["t_start"]
        CONSOLE.print(
            f"  [dim][progress {100.0 * min(1.0, done_u / tot_u):5.1f}%][/] {desc}: {fmt_dur(dt)} "
            f"(elapsed {fmt_dur(tot_elapsed)}, ETA ~{fmt_dur(rem_u * rate)})"
        )
    return dt


def compare_logits(
    oracle_lg: np.ndarray,
    test_lg: np.ndarray,
    oracle_ids: np.ndarray,
    n_prompt_out: int,
    sampled_positions: bool,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[dict]:
    n_pos, n_vocab = oracle_lg.shape
    if sampled_positions and n_pos > 32:
        step = max(1, n_pos // 24)
        pos_list = sorted(set(list(range(0, n_pos, step)) + list(range(max(0, n_pos - 16), n_pos))))
    else:
        pos_list = list(range(n_pos))

    rows: list[dict] = []
    total_p = len(pos_list)
    for idx_p, pos in enumerate(pos_list):
        a = oracle_lg[pos]
        b = test_lg[pos]
        diff = a - b
        max_abs = float(np.max(np.abs(diff)))
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        rel_rms = float(np.linalg.norm(diff)) / max(na, 1e-12)
        cosine = float(np.dot(a.astype(np.float64), b.astype(np.float64)) / max(na * nb, 1e-12))

        la = log_softmax_f64(a)
        lb = log_softmax_f64(b)
        pa = np.exp(la)
        kl = float(np.sum(pa * (la - lb)))
        if kl < 0.0 and kl > -1e-9:
            kl = 0.0

        top1_a = int(np.argmax(a))
        top1_b = int(np.argmax(b))
        top1_agree = 1 if top1_a == top1_b else 0

        # Teacher-forced target token: next input token during prefill, or oracle greedy pick
        tf_tok = int(oracle_ids[pos + 1]) if (pos + 1 < n_pos) else top1_a
        nll_delta = float(abs((-lb[tf_tok]) - (-la[tf_tok])))

        # Top-K overlap via argpartition
        k20 = min(20, n_vocab)
        k5 = min(5, n_vocab)
        idx20_a = set(np.argpartition(a, -k20)[-k20:].tolist())
        idx20_b = set(np.argpartition(b, -k20)[-k20:].tolist())
        top20 = len(idx20_a & idx20_b) / k20
        idx5_a = set(np.argpartition(a, -k5)[-k5:].tolist())
        idx5_b = set(np.argpartition(b, -k5)[-k5:].tolist())
        top5 = len(idx5_a & idx5_b) / k5

        rows.append(
            {
                "pos": pos,
                "phase": "prefill" if pos < n_prompt_out else "decode",
                "max_abs_diff": max_abs,
                "rel_rms": rel_rms,
                "cosine": cosine,
                "kl_nats": kl,
                "nll_delta": nll_delta,
                "top1_agree": top1_agree,
                "top5_overlap": top5,
                "top20_overlap": top20,
            }
        )
        if progress_cb and ((idx_p + 1) % 32 == 0 or idx_p + 1 == total_p):
            progress_cb(idx_p + 1, total_p)
    return rows


def collect_gcov_coverage(cov_dir: Path) -> list[dict]:
    """Run gcov -b -j on build-cov/*.gcda and return per-source-file stats."""
    gcdas = sorted(cov_dir.glob("*.gcda"))
    if not gcdas:
        return []

    src_stats: dict[str, dict[str, int]] = {}
    with tempfile.TemporaryDirectory(prefix="lfmx_gcov_") as td:
        cmd = ["gcov", "-b", "-j", "-o", str(cov_dir)] + [str(g) for g in gcdas]
        subprocess.run(cmd, cwd=td, capture_output=True, text=True, check=True)
        for jf in sorted(Path(td).glob("*.gcov.json.gz")):
            with gzip.open(jf, "rt", encoding="utf-8") as gz:
                doc = json.load(gz)
            for fobj in doc.get("files", []):
                fname = fobj.get("file", "")
                # Normalize to repo-relative path under src/
                try:
                    rel = str(Path(fname).resolve().relative_to(REPO_ROOT))
                except Exception:
                    continue
                if not rel.startswith("src/") or not rel.endswith(".c"):
                    continue
                st = src_stats.setdefault(
                    rel,
                    {
                        "lines_hit": 0,
                        "lines_total": 0,
                        "branches_hit": 0,
                        "branches_total": 0,
                        "funcs_hit": 0,
                        "funcs_total": 0,
                    },
                )
                for fn in fobj.get("functions", []):
                    st["funcs_total"] += 1
                    if fn.get("execution_count", 0) > 0:
                        st["funcs_hit"] += 1
                for ln in fobj.get("lines", []):
                    st["lines_total"] += 1
                    if ln.get("count", 0) > 0:
                        st["lines_hit"] += 1
                    for br in ln.get("branches", []):
                        st["branches_total"] += 1
                        if br.get("count", 0) > 0:
                            st["branches_hit"] += 1

    rows: list[dict] = []
    for rel, st in sorted(src_stats.items()):
        lpct = (100.0 * st["lines_hit"] / st["lines_total"]) if st["lines_total"] else 0.0
        bpct = (100.0 * st["branches_hit"] / st["branches_total"]) if st["branches_total"] else 0.0
        fpct = (100.0 * st["funcs_hit"] / st["funcs_total"]) if st["funcs_total"] else 0.0
        rows.append(
            {
                "file": rel,
                **st,
                "line_pct": lpct,
                "branch_pct": bpct,
                "func_pct": fpct,
            }
        )
    return rows


def render_drift_plot(rows: list[dict], out_png: Path, commit: str) -> None:
    if not rows:
        return
    # Reshape metrics into long form cleanly for 3-row Altair facet per model/case
    long_rows: list[dict] = []
    boundaries: dict[tuple[str, str], int] = {}
    for r in rows:
        label = f"{r['model']} [{r['case']}]"
        if r["phase"] == "prefill":
            boundaries[label] = max(boundaries.get(label, 0), r["pos"])
        for metric, val in (
            ("KL(oracle || lfmolith) [nats]", r["kl_nats"]),
            ("Max |Δlogit|", r["max_abs_diff"]),
            ("Top-20 Overlap", r["top20_overlap"]),
        ):
            long_rows.append(
                {
                    "series": label,
                    "pos": r["pos"],
                    "metric": metric,
                    "value": val,
                    "phase": r["phase"],
                }
            )

    base = alt.Chart(alt.InlineData(values=long_rows)).encode(
        x=alt.X("pos:Q", title="Token Position (prefill -> decode)"),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=True)),
        color=alt.Color("series:N", title="Model / Suite"),
    )
    lines = base.mark_line(strokeWidth=1.8, opacity=0.9).encode(
        detail="series:N"
    )
    chart = (
        lines.facet(
            row=alt.Row(
                "metric:N",
                sort=[
                    "KL(oracle || lfmolith) [nats]",
                    "Max |Δlogit|",
                    "Top-20 Overlap",
                ],
                title=None,
            ),
        )
        .resolve_scale(y="independent")
        .properties(
            title=alt.TitleParams(
                text=f"lfmolith ({commit}) vs llama.cpp SYCL — Per-Position Logit Parity",
                subtitle="Matched input token IDs across prompt prefill & greedy decode",
                font=FONT_SANS,
                fontSize=15,
                subtitleFont=FONT_SANS,
                subtitleFontSize=11,
            )
        )
        .configure_axis(labelFont=FONT_MONO, titleFont=FONT_SANS)
        .configure_legend(labelFont=FONT_SANS, titleFont=FONT_SANS, orient="bottom")
        .configure_header(labelFont=FONT_SANS, labelFontWeight="bold")
    )
    chart.save(str(out_png), scale_factor=2.0)


def render_coverage_plot(cov_rows: list[dict], out_png: Path, commit: str, scope_label: str) -> None:
    if not cov_rows:
        return
    long_rows: list[dict] = []
    for r in cov_rows:
        long_rows.append({"file": r["file"], "kind": "Line %", "pct": round(r["line_pct"], 2)})
        long_rows.append({"file": r["file"], "kind": "Branch %", "pct": round(r["branch_pct"], 2)})

    bars = (
        alt.Chart(alt.InlineData(values=long_rows))
        .mark_bar(size=10)
        .encode(
            x=alt.X("pct:Q", title="Coverage (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("file:N", title=None, sort="-x"),
            yOffset="kind:N",
            color=alt.Color("kind:N", title=None, scale=alt.Scale(range=["#2563eb", "#0d9488"])),
        )
        .properties(
            width=620,
            height=max(260, len(cov_rows) * 26),
            title=alt.TitleParams(
                text=f"lfmolith ({commit}) Code Coverage ({scope_label})",
                subtitle="GCC gcov line & branch coverage under src/",
                font=FONT_SANS,
                fontSize=15,
                subtitleFont=FONT_SANS,
                subtitleFontSize=11,
            ),
        )
        .configure_axis(labelFont=FONT_MONO, titleFont=FONT_SANS)
        .configure_legend(labelFont=FONT_SANS, orient="top")
    )
    bars.save(str(out_png), scale_factor=2.0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify lfmolith logits against llama.cpp SYCL oracle with gcov coverage & plots."
    )
    p.add_argument(
        "--sycl",
        type=Path,
        default=os.environ.get("LLAMA_SYCL_DIR"),
        help="Path to llama.cpp SYCL build directory (or bin/ directory) [env: LLAMA_SYCL_DIR]",
    )
    p.add_argument(
        "--llama-src",
        type=Path,
        default=None,
        help="Optional path to llama.cpp source tree (auto-detected from CMakeCache.txt)",
    )
    p.add_argument(
        "--oneapi-setvars",
        type=Path,
        default=Path("/opt/intel/oneapi/setvars.sh"),
        help="Intel oneAPI setvars.sh path (default: /opt/intel/oneapi/setvars.sh)",
    )
    p.add_argument("-m", "--model", action="append", default=[], help="GGUF model path or Label=PATH (repeatable)")
    p.add_argument("--suite", choices=("short", "medium", "all"), default="all", help="Suite size (default: all)")
    p.add_argument(
        "--positions",
        choices=("all", "sampled"),
        default="all",
        help="Evaluate metrics at every position or sampled subset (default: all)",
    )
    p.add_argument("-t", "--threads", type=int, default=14, help="CPU threads (default: 14)")
    p.add_argument("--ctx", type=int, default=4096, help="Context size (default: 4096)")
    p.add_argument("--chunk-size", type=int, default=512, help="Oracle/chunk batch size check (default: 512)")
    p.add_argument("--calibrate-cpu", action=argparse.BooleanOptionalAction, default=False, help="Run SYCL vs CPU calibration on short suite")
    p.add_argument("--check-chunking", action=argparse.BooleanOptionalAction, default=True, help="Check split-prefill (--chunk-size 64) vs default chunking")
    p.add_argument("--coverage", action=argparse.BooleanOptionalAction, default=True, help="Build & run with gcov coverage (default: on)")
    p.add_argument("--include-unit-tests", action=argparse.BooleanOptionalAction, default=False, help="Also run make check-cov inside coverage counters")
    p.add_argument("--lfmolith", type=Path, default=None, help="Explicit lfmolith binary path")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "verify", help="Output directory for CSVs and plots")
    p.add_argument("--lock", type=Path, default=Path("/tmp/lfm_gpu_bench.lock"), help="GPU lock file path")
    p.add_argument("--min-top1", type=float, default=0.85, help="Minimum top-1 agreement rate gate (default: 0.85)")
    p.add_argument("--min-top20", type=float, default=0.85, help="Minimum top-20 overlap gate (default: 0.85)")
    p.add_argument("--max-kl", type=float, default=0.05, help="Maximum mean KL divergence gate in nats (default: 0.05)")
    p.add_argument("--min-cosine", type=float, default=0.995, help="Minimum mean logit cosine similarity gate (default: 0.995)")
    p.add_argument("--commit", action=argparse.BooleanOptionalAction, default=None, help="Commit generated docs/verify artifacts (default: auto when --tag is passed)")
    p.add_argument("--tag", action=argparse.BooleanOptionalAction, default=False, help="Force-update git tag 'verified' if all gates pass")
    p.add_argument("--allow-dirty-tag", action=argparse.BooleanOptionalAction, default=False, help="Allow --commit/--tag even when unrelated git working tree changes exist")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if not args.sycl:
        raise SystemExit("error: --sycl PATH (or LLAMA_SYCL_DIR) is required")

    commit = git_short_commit()
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    phase_timings: dict[str, float] = {}

    env = load_oneapi_env(args.oneapi_setvars, dict(os.environ))
    _, sycl_bin_dir, llama_src_dir = resolve_sycl_paths(Path(args.sycl), args.llama_src)
    oracle_bin = build_sycl_oracle(sycl_bin_dir, llama_src_dir, out_dir / ".cache", env)

    if args.lfmolith:
        lfm_bin = args.lfmolith.expanduser().resolve()
    elif args.coverage:
        lfm_bin = REPO_ROOT / "bin" / "lfmolith-cov"
    else:
        lfm_bin = REPO_ROOT / "bin" / "lfmolith"

    # Discover models early using a lightweight info check once binary exists
    if not lfm_bin.is_file() and not (args.coverage and not args.lfmolith):
        subprocess.run(["make"], cwd=REPO_ROOT, env=env, check=True)
    elif args.coverage and not args.lfmolith and not lfm_bin.is_file():
        subprocess.run(["make", "coverage-bin"], cwd=REPO_ROOT, env=env, check=True)

    models = parse_model_args(args.model, lfm_bin, env)

    # Precompute weighted ETA plan across build, unit tests, all (model, suite) cases, and coverage
    build_units = 6.0 if (args.coverage and not args.lfmolith) else 0.0
    unit_units = 18.0 if (args.coverage and args.include_unit_tests) else 0.0
    cov_units = 5.0 if args.coverage else 0.0
    case_plan: list[tuple[ModelSpec, str, str, int, float, float, float]] = []
    for m in models:
        for case_name, prompt_txt, gen_toks in build_suite_prompts(m.arch, args.suite):
            est_orc = est_case_seconds(m.path, len(prompt_txt), gen_toks, is_oracle=True)
            est_lfm = est_case_seconds(m.path, len(prompt_txt), gen_toks, is_oracle=False)
            est_cmp = max(1.0, len(prompt_txt) / 150.0)
            case_plan.append((m, case_name, prompt_txt, gen_toks, est_orc, est_lfm, est_cmp))

    total_units = build_units + unit_units + cov_units + sum(
        eo + el + ec + (eo * 0.8 if (args.calibrate_cpu and cn == "short") else 0.0) + (el if (args.check_chunking and cn == "short") else 0.0)
        for _, cn, _, _, eo, el, ec in case_plan
    )
    CONSOLE.print(
        f"[cyan]Verification plan:[/] {len(models)} model(s), {len(case_plan)} case(s), "
        f"initial estimate ~{fmt_dur(total_units)}"
    )

    all_pos_rows: list[dict] = []
    summary_rows: list[dict] = []
    all_passed = True
    eta_state: dict[str, float] = {
        "total_units": max(total_units, 1.0),
        "done_units": 0.0,
        "elapsed_work": 0.0,
        "t_start": time.monotonic(),
    }

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(bar_width=28),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        console=CONSOLE,
        transient=False,
    )

    with progress, tempfile.TemporaryDirectory(prefix="lfmx_verify_") as td_str:
        overall_task = progress.add_task("Overall", total=max(total_units, 1.0))
        step_task = progress.add_task("Initializing", total=1.0)
        td = Path(td_str)

        if args.coverage and not args.lfmolith:
            dt = run_cmd_progress(
                ["make", "coverage-bin"],
                cwd=REPO_ROOT,
                env=env,
                desc="Build coverage-bin",
                progress=progress,
                overall_task=overall_task,
                step_task=step_task,
                overall_units=build_units,
                est_sec=6.0,
                eta_state=eta_state,
            )
            phase_timings["build"] = phase_timings.get("build", 0.0) + dt
            subprocess.run(["make", "coverage-reset"], cwd=REPO_ROOT, env=env, check=True)
            if args.include_unit_tests:
                dt = run_cmd_progress(
                    ["make", "check-cov"],
                    cwd=REPO_ROOT,
                    env=env,
                    desc="Unit tests (make check-cov)",
                    progress=progress,
                    overall_task=overall_task,
                    step_task=step_task,
                    overall_units=unit_units,
                    est_sec=18.0,
                    eta_state=eta_state,
                )
                phase_timings["unit_tests"] = phase_timings.get("unit_tests", 0.0) + dt

        cur_model_lbl: str | None = None
        for idx_c, (m, case_name, prompt_txt, gen_toks, est_orc, est_lfm, est_cmp) in enumerate(case_plan, 1):
            if m.label != cur_model_lbl:
                CONSOLE.rule(f"[bold]{m.label}[/] (arch={m.arch})")
                cur_model_lbl = m.label
            tag = f"[{idx_c}/{len(case_plan)} {m.label}/{case_name}]"
            p_file = td / f"{m.label}_{case_name}_prompt.txt"
            p_file.write_text(prompt_txt, encoding="utf-8")

            # 1. Separate tokenizer check
            tok_lfm = json.loads(
                subprocess.check_output(
                    [str(lfm_bin), "logits", str(m.path), "--prompt-file", str(p_file), "--dump-tokens"],
                    env=env,
                    text=True,
                )
            )["tokens"]
            tok_orc = json.loads(
                subprocess.check_output(
                    [
                        str(oracle_bin),
                        str(m.path),
                        "--backend-dir",
                        str(sycl_bin_dir),
                        "--prompt-file",
                        str(p_file),
                        "--dump-tokens",
                    ],
                    env=env,
                    text=True,
                )
            )["tokens"]
            tok_exact = tok_lfm == tok_orc
            CONSOLE.print(
                f"  {tag} tokenizer: lfmolith={len(tok_lfm)} oracle={len(tok_orc)} exact={tok_exact}"
            )

            # Always feed identical oracle token IDs into both engines
            ids_file = td / f"{m.label}_{case_name}_ids.txt"
            ids_file.write_text(" ".join(str(x) for x in tok_orc), encoding="utf-8")

            orc_bin_out = td / f"{m.label}_{case_name}_orc.bin"
            lfm_bin_out = td / f"{m.label}_{case_name}_lfm.bin"

            with gpu_lock(args.lock):
                dt_orc = run_cmd_progress(
                    [
                        str(oracle_bin),
                        str(m.path),
                        "--backend-dir",
                        str(sycl_bin_dir),
                        "--ids-file",
                        str(ids_file),
                        "--all-pos",
                        "--gen",
                        str(gen_toks),
                        "--ctx",
                        str(args.ctx),
                        "--chunk-size",
                        str(args.chunk_size),
                        "-t",
                        str(args.threads),
                        "-o",
                        str(orc_bin_out),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                    desc=f"{tag} sycl_oracle",
                    progress=progress,
                    overall_task=overall_task,
                    step_task=step_task,
                    overall_units=est_orc,
                    est_sec=est_orc,
                    eta_state=eta_state,
                )
                phase_timings["sycl_oracle"] = phase_timings.get("sycl_oracle", 0.0) + dt_orc
                dt_lfm = run_cmd_progress(
                    [
                        str(lfm_bin),
                        "logits",
                        str(m.path),
                        "--ids-file",
                        str(ids_file),
                        "--all-pos",
                        "--gen",
                        str(gen_toks),
                        "--ctx",
                        str(args.ctx),
                        "-t",
                        str(args.threads),
                        "-o",
                        str(lfm_bin_out),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                    desc=f"{tag} lfmolith logits",
                    progress=progress,
                    overall_task=overall_task,
                    step_task=step_task,
                    overall_units=est_lfm,
                    est_sec=est_lfm,
                    eta_state=eta_state,
                )
                phase_timings["lfmolith"] = phase_timings.get("lfmolith", 0.0) + dt_lfm

            t_cmp0 = time.monotonic()
            n_p_orc, _, o_ids, o_lg = read_logits_bin(orc_bin_out)
            n_p_lfm, _, l_ids, l_lg = read_logits_bin(lfm_bin_out)
            orc_bin_out.unlink(missing_ok=True)
            lfm_bin_out.unlink(missing_ok=True)
            assert n_p_orc == n_p_lfm
            progress.update(step_task, description=f"{tag} compare_logits", total=max(n_p_orc, 1), completed=0)
            cmp_adv = [0.0]

            def on_cmp(done: int, tot: int) -> None:
                progress.update(step_task, total=max(tot, 1), completed=done)
                want = est_cmp * (done / max(tot, 1))
                if want > cmp_adv[0]:
                    progress.advance(overall_task, want - cmp_adv[0])
                    cmp_adv[0] = want

            pos_rows = compare_logits(o_lg, l_lg, o_ids, n_p_orc, args.positions == "sampled", progress_cb=on_cmp)
            if est_cmp > cmp_adv[0]:
                progress.advance(overall_task, est_cmp - cmp_adv[0])
            dt_cmp = time.monotonic() - t_cmp0
            phase_timings["compare"] = phase_timings.get("compare", 0.0) + dt_cmp
            eta_state["done_units"] += est_cmp
            eta_state["elapsed_work"] += dt_cmp
            for pr in pos_rows:
                all_pos_rows.append({"model": m.label, "arch": m.arch, "case": case_name, **pr})

            mean_kl = float(np.mean([r["kl_nats"] for r in pos_rows]))
            max_kl = float(np.max([r["kl_nats"] for r in pos_rows]))
            mean_cos = float(np.mean([r["cosine"] for r in pos_rows]))
            max_abs = float(np.max([r["max_abs_diff"] for r in pos_rows]))
            mean_nll = float(np.mean([r["nll_delta"] for r in pos_rows]))
            top1 = float(np.mean([r["top1_agree"] for r in pos_rows]))
            top5 = float(np.mean([r["top5_overlap"] for r in pos_rows]))
            top20 = float(np.mean([r["top20_overlap"] for r in pos_rows]))

            passed = (
                top1 >= args.min_top1
                and top20 >= args.min_top20
                and mean_kl <= args.max_kl
                and mean_cos >= args.min_cosine
            )
            if not passed:
                all_passed = False
                worst = sorted(pos_rows, key=lambda r: r["kl_nats"], reverse=True)[:5]
                CONSOLE.print(f"  [red]FAIL worst KL positions for {m.label} [{case_name}]:[/]")
                for wr in worst:
                    CONSOLE.print(
                        f"    pos={wr['pos']:4d} ({wr['phase']:7s}) tok={int(o_ids[wr['pos']]):6d} "
                        f"kl={wr['kl_nats']:.4f} max_abs={wr['max_abs_diff']:.3f} cos={wr['cosine']:.5f} top1={wr['top1_agree']}"
                    )

            summary_rows.append(
                {
                    "model": m.label,
                    "case": case_name,
                    "n_tok": len(tok_orc),
                    "n_gen": gen_toks,
                    "tok_exact": tok_exact,
                    "mean_kl": mean_kl,
                    "max_kl": max_kl,
                    "mean_cos": mean_cos,
                    "max_abs": max_abs,
                    "mean_nll_delta": mean_nll,
                    "top1": top1,
                    "top5": top5,
                    "top20": top20,
                    "status": "PASS" if passed else "FAIL",
                }
            )

            # Optional SYCL vs CPU baseline calibration on short case
            if args.calibrate_cpu and case_name == "short":
                cpu_bin_out = td / f"{m.label}_short_cpu.bin"
                dt_cal = run_cmd_progress(
                    [
                        str(oracle_bin),
                        str(m.path),
                        "--backend-dir",
                        str(sycl_bin_dir),
                        "--ids-file",
                        str(ids_file),
                        "--all-pos",
                        "--gen",
                        str(gen_toks),
                        "--ctx",
                        str(args.ctx),
                        "--chunk-size",
                        str(args.chunk_size),
                        "--ngl",
                        "0",
                        "-t",
                        str(args.threads),
                        "-o",
                        str(cpu_bin_out),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                    desc=f"{tag} llama-cpu calibrate",
                    progress=progress,
                    overall_task=overall_task,
                    step_task=step_task,
                    overall_units=est_orc * 0.8,
                    est_sec=est_orc * 0.8,
                    eta_state=eta_state,
                )
                phase_timings["calibrate_cpu"] = phase_timings.get("calibrate_cpu", 0.0) + dt_cal
                _, _, c_ids, c_lg = read_logits_bin(cpu_bin_out)
                cpu_bin_out.unlink(missing_ok=True)
                cal_rows = compare_logits(c_lg, o_lg, c_ids, n_p_orc, args.positions == "sampled")
                del c_lg
                CONSOLE.print(
                    f"  [dim]calibration (llama-cpu vs llama-sycl short): "
                    f"mean_kl={np.mean([r['kl_nats'] for r in cal_rows]):.5f} "
                    f"top1={100*np.mean([r['top1_agree'] for r in cal_rows]):.1f}% "
                    f"max_abs={np.max([r['max_abs_diff'] for r in cal_rows]):.3f}[/]"
                )

            # Optional split-prefill consistency check on short case
            if args.check_chunking and case_name == "short":
                chk_bin_out = td / f"{m.label}_short_chunk64.bin"
                with gpu_lock(args.lock):
                    dt_chk = run_cmd_progress(
                        [
                            str(lfm_bin),
                            "logits",
                            str(m.path),
                            "--ids-file",
                            str(ids_file),
                            "--all-pos",
                            "--gen",
                            str(gen_toks),
                            "--ctx",
                            str(args.ctx),
                            "--chunk-size",
                            "64",
                            "-t",
                            str(args.threads),
                            "-o",
                            str(chk_bin_out),
                        ],
                        cwd=REPO_ROOT,
                        env=env,
                        desc=f"{tag} chunk=64 check",
                        progress=progress,
                        overall_task=overall_task,
                        step_task=step_task,
                        overall_units=est_lfm,
                        est_sec=est_lfm,
                        eta_state=eta_state,
                    )
                    phase_timings["chunk64"] = phase_timings.get("chunk64", 0.0) + dt_chk
                _, _, _, chk_lg = read_logits_bin(chk_bin_out)
                chk_bin_out.unlink(missing_ok=True)
                chk_rows = compare_logits(l_lg, chk_lg, l_ids, n_p_lfm, False)
                del chk_lg
                chk_kl = float(np.mean([r["kl_nats"] for r in chk_rows]))
                chk_top1 = float(np.mean([r["top1_agree"] for r in chk_rows]))
                CONSOLE.print(
                    f"  [dim]chunk consistency (auto vs chunk=64): mean_kl={chk_kl:.6f} top1={100*chk_top1:.1f}%[/]"
                )
            del o_lg, l_lg

        if args.coverage and (REPO_ROOT / "build-cov").is_dir():
            t_cov0 = time.monotonic()
            cov_rows = collect_gcov_coverage(REPO_ROOT / "build-cov")
            dt_cov = time.monotonic() - t_cov0
            phase_timings["gcov"] = dt_cov
            progress.advance(overall_task, cov_units)
            progress.update(step_task, description=f"gcov coverage ({fmt_dur(dt_cov)})", total=1.0, completed=1.0)
        else:
            cov_rows = []
        progress.update(overall_task, completed=progress.tasks[overall_task].total or 1.0)
        progress.update(step_task, description="Done", total=1.0, completed=1.0)

    total_wall = time.monotonic() - eta_state["t_start"]
    if phase_timings:
        parts = "  ".join(f"{k}={fmt_dur(v)}" for k, v in phase_timings.items())
        CONSOLE.print(f"[cyan]Timings:[/] total={fmt_dur(total_wall)}  ({parts})")

    # Print summary table
    tbl = Table(title=f"lfmolith ({commit}) vs llama.cpp SYCL Oracle Summary", expand=False)
    for col in ("Model", "Suite", "Tok(P+G)", "TokMatch", "Mean KL", "Max KL", "Cosine", "Max|Δ|", "ΔNLL", "Top1", "Top5", "Top20", "Gate"):
        tbl.add_column(col, no_wrap=True, justify="right" if col not in ("Model", "Suite", "TokMatch", "Gate") else "left")
    for s in summary_rows:
        tbl.add_row(
            s["model"],
            s["case"],
            f"{s['n_tok']}+{s['n_gen']}",
            "yes" if s["tok_exact"] else "DIFF",
            f"{s['mean_kl']:.5f}",
            f"{s['max_kl']:.5f}",
            f"{s['mean_cos']:.5f}",
            f"{s['max_abs']:.3f}",
            f"{s['mean_nll_delta']:.5f}",
            f"{100*s['top1']:.1f}%",
            f"{100*s['top5']:.1f}%",
            f"{100*s['top20']:.1f}%",
            f"[green]{s['status']}[/]" if s["status"] == "PASS" else f"[red]{s['status']}[/]",
        )
    CONSOLE.print(tbl)

    # Save CSVs & drift plot
    pos_csv = out_dir / f"{ts}_sycl_oracle_positions_{commit}.csv"
    with open(pos_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_pos_rows[0].keys()))
        w.writeheader()
        w.writerows(all_pos_rows)

    sum_csv = out_dir / f"{ts}_sycl_oracle_summary_{commit}.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    drift_png = out_dir / f"{ts}_sycl_oracle_drift_{commit}.png"
    render_drift_plot(all_pos_rows, drift_png, commit)
    CONSOLE.print(f"[green]Wrote[/] {sum_csv}")
    CONSOLE.print(f"[green]Wrote[/] {pos_csv}")
    CONSOLE.print(f"[green]Wrote[/] {drift_png}")
    generated_files: list[Path] = [sum_csv, pos_csv, drift_png]

    # Coverage report
    if cov_rows:
        ctbl = Table(title=f"Code Coverage ({'unit+oracle' if args.include_unit_tests else 'oracle runs'})")
        for col in ("File", "Lines", "Line %", "Branches", "Branch %", "Funcs", "Func %"):
            ctbl.add_column(col, justify="left" if col == "File" else "right")
        tot_lh = sum(r["lines_hit"] for r in cov_rows)
        tot_lt = sum(r["lines_total"] for r in cov_rows)
        tot_bh = sum(r["branches_hit"] for r in cov_rows)
        tot_bt = sum(r["branches_total"] for r in cov_rows)
        tot_fh = sum(r["funcs_hit"] for r in cov_rows)
        tot_ft = sum(r["funcs_total"] for r in cov_rows)
        for r in cov_rows:
            ctbl.add_row(
                r["file"],
                f"{r['lines_hit']}/{r['lines_total']}",
                f"{r['line_pct']:.1f}%",
                f"{r['branches_hit']}/{r['branches_total']}",
                f"{r['branch_pct']:.1f}%",
                f"{r['funcs_hit']}/{r['funcs_total']}",
                f"{r['func_pct']:.1f}%",
            )
        ctbl.add_row(
            "[bold]TOTAL[/]",
            f"[bold]{tot_lh}/{tot_lt}[/]",
            f"[bold]{(100.0 * tot_lh / tot_lt) if tot_lt else 0.0:.1f}%[/]",
            f"[bold]{tot_bh}/{tot_bt}[/]",
            f"[bold]{(100.0 * tot_bh / tot_bt) if tot_bt else 0.0:.1f}%[/]",
            f"[bold]{tot_fh}/{tot_ft}[/]",
            f"[bold]{(100.0 * tot_fh / tot_ft) if tot_ft else 0.0:.1f}%[/]",
        )
        CONSOLE.print(ctbl)

        cov_csv = out_dir / f"{ts}_sycl_oracle_coverage_{commit}.csv"
        with open(cov_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys()))
            w.writeheader()
            w.writerows(cov_rows)
        cov_png = out_dir / f"{ts}_sycl_oracle_coverage_{commit}.png"
        render_coverage_plot(
            cov_rows, cov_png, commit, "unit + oracle" if args.include_unit_tests else "oracle runs"
        )
        CONSOLE.print(f"[green]Wrote[/] {cov_csv}")
        CONSOLE.print(f"[green]Wrote[/] {cov_png}")
        generated_files.extend([cov_csv, cov_png])

    summary_lines = [f"Verified against llama.cpp SYCL oracle on {commit}:"]
    for s in summary_rows:
        summary_lines.append(
            f"- {s['model']} [{s['case']}]: kl={s['mean_kl']:.5f}, cos={s['mean_cos']:.5f}, top1={100*s['top1']:.1f}%, top20={100*s['top20']:.1f}%"
        )

    # Optional standardized commit of generated verification artifacts
    want_commit = args.commit is True or (args.commit is None and args.tag and all_passed)
    target_commit = commit
    if want_commit:
        other_dirty = git_dirty_paths_outside(generated_files)
        if other_dirty and not args.allow_dirty_tag:
            CONSOLE.print(
                f"[red]Not committing verification artifacts: unrelated git changes exist ({', '.join(other_dirty[:5])}).[/]"
            )
            if args.tag:
                all_passed = False
        else:
            new_commit = git_commit_paths(
                generated_files,
                f"verify: record SYCL oracle results for {commit}",
                summary_lines,
            )
            if new_commit:
                target_commit = new_commit
                CONSOLE.print(f"[green]Committed verification artifacts -> {target_commit}[/]")

    # Optional git tag `verified`
    if args.tag:
        if not all_passed:
            CONSOLE.print("[red]Not tagging 'verified' because at least one gate failed.[/]")
        elif not args.allow_dirty_tag and not git_is_clean():
            CONSOLE.print("[red]Not tagging 'verified': git working tree is dirty (commit first or pass --allow-dirty-tag).[/]")
            all_passed = False
        else:
            subprocess.run(
                ["git", "tag", "-f", "-a", "verified", "-m", "\n".join(summary_lines)],
                cwd=REPO_ROOT,
                check=True,
            )
            CONSOLE.print(f"[green]Updated git tag 'verified' -> {target_commit}[/]")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
