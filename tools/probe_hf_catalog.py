#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Probe Hugging Face GGUF variants against xellm's real C planner.

Compiles a tiny shim linking src/core/gguf.c and src/core/model_plan.c, fetches
only the leading prefix bytes of each shard via HTTPS Range requests, and runs
gguf_open_prefixes() + xellm_plan_from_tensors().
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
SHIM_BIN = Path("/tmp/xellm_plan_probe")
SHIM_SRC = r"""
#include "gguf.h"
#include "model.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3 || ((argc - 1) % 2) != 0) {
        fprintf(stderr, "usage: %s <prefix_path> <real_size> [...]\n", argv[0]);
        return 2;
    }
    int n = (argc - 1) / 2;
    const char **paths = calloc((size_t)n, sizeof(*paths));
    uint64_t *sizes = calloc((size_t)n, sizeof(*sizes));
    if (!paths || !sizes) { free(paths); free(sizes); return 2; }
    for (int i = 0; i < n; i++) {
        paths[i] = argv[1 + 2 * i];
        sizes[i] = strtoull(argv[2 + 2 * i], NULL, 10);
    }
    gguf_file g;
    char err[512] = {0};
    if (gguf_open_prefixes(&g, paths, sizes, n, err, sizeof err) != 0) {
        fprintf(stderr, "gguf_open_prefixes: %s\n", err[0] ? err : "failed");
        free(paths); free(sizes);
        return 1;
    }
    xellm_config cfg;
    int rc = xellm_plan_from_tensors(g.tensors, (int)g.n_tensors, &cfg, err, sizeof err);
    gguf_close(&g);
    free(paths); free(sizes);
    if (rc != 0) {
        fprintf(stderr, "%s\n", err[0] ? err : "plan failed");
        return 1;
    }
    return 0;
}
"""

SKIP_RE = re.compile(
    r"^(?:UD-)?(?:BF16|F16|Q2_[A-Z0-9_]+|Q3_[A-Z0-9_]+|IQ1_[A-Z0-9_]+|IQ2_[A-Z0-9_]+|IQ3_[A-Z0-9_]+|PQ2_[A-Z0-9_]+)$",
    re.IGNORECASE,
)


def ensure_probe_bin() -> Path:
    deps = [
        ROOT / "src/core/gguf.c",
        ROOT / "src/core/gguf.h",
        ROOT / "src/core/model_plan.c",
        ROOT / "src/core/model_int.h",
        ROOT / "src/core/model.h",
    ]
    newest = max(p.stat().st_mtime for p in deps if p.exists())
    if SHIM_BIN.exists() and SHIM_BIN.stat().st_mtime >= newest:
        return SHIM_BIN
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as tf:
        tf.write(SHIM_SRC)
        c_path = Path(tf.name)
    try:
        cmd = [
            "cc",
            "-O2",
            "-std=gnu11",
            "-I", str(ROOT / "src"),
            "-I", str(ROOT / "src/core"),
            "-I", str(ROOT / "src/gpu"),
            str(c_path),
            str(ROOT / "src/core/gguf.c"),
            str(ROOT / "src/core/model_plan.c"),
            "-lm",
            "-o", str(SHIM_BIN),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile probe shim:\n{res.stderr}")
    finally:
        c_path.unlink(missing_ok=True)
    return SHIM_BIN


def hf_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": "xellm-probe/1"}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if extra:
        headers.update(extra)
    return headers


def fetch_json(url: str) -> object:
    req = urllib.request.Request(url, headers=hf_headers())
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_prefix(repo: str, rev: str, path: str, nbytes: int) -> bytes:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
    req = urllib.request.Request(url, headers=hf_headers({"Range": f"bytes=0-{nbytes - 1}"}))
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def parse_catalog(catalog_path: Path) -> list[dict]:
    text = catalog_path.read_text(encoding="utf-8")
    arrays: dict[str, list[tuple[str, bool]]] = {}
    for m in re.finditer(r"static const hf_variant\s+(\w+)\s*\[\]\s*=\s*\{(.*?)\};", text, re.S):
        name, body = m.group(1), m.group(2)
        entries: list[tuple[str, bool]] = []
        for line in body.splitlines():
            line = line.strip()
            dm = re.match(r'DISABLED\("([^"]+)"\)', line)
            if dm:
                entries.append((dm.group(1), True))
                continue
            vm = re.match(r'VARIANT\("([^"]+)"', line)
            if vm:
                entries.append((vm.group(1), False))
                continue
            rm = re.match(r'\{"([^"]+)",\s*\w+', line)
            if rm:
                entries.append((rm.group(1), False))
        arrays[name] = entries

    cat_m = re.search(r"const hf_model_entry hf_catalog\[\]\s*=\s*\{(.*?)\};", text, re.S)
    if not cat_m:
        raise RuntimeError(f"Could not find hf_catalog[] in {catalog_path}")
    repos: list[dict] = []
    for em in re.finditer(
        r'\{"([^"]+)",\s*"([^"]+)",\s*"([0-9a-f]+)",\s*(\w+),',
        cat_m.group(1),
    ):
        label, repo, commit, var_arr = em.groups()
        repos.append({
            "label": label,
            "repo": repo,
            "commit": commit,
            "var_array": var_arr,
            "variants": arrays.get(var_arr, []),
        })
    return repos


def match_variant(files: list[dict], tag: str) -> list[dict]:
    matched = []
    t_lo = tag.lower()
    shard_re = re.compile(rf"[-.]{re.escape(t_lo)}-\d{{5}}-of-\d{{5}}\.gguf$", re.IGNORECASE)
    for it in files:
        p = it.get("path", "")
        pl = p.lower()
        if not pl.endswith(".gguf"):
            continue
        base = p.split("/")[-1]
        bl = base.lower()
        if "mmproj" in bl or "dspark" in bl or "dflash" in bl or "mtp-" in bl or "imatrix" in bl or pl.startswith("mtp/"):
            continue
        if bl.endswith(f"-{t_lo}.gguf") or bl.endswith(f".{t_lo}.gguf"):
            matched.append(it)
        elif "/" in p and p.split("/")[0].lower() == t_lo:
            matched.append(it)
        elif shard_re.search(bl):
            matched.append(it)
    return sorted(matched, key=lambda x: x["path"])


def should_skip(tag: str, include_skipped: bool) -> bool:
    if include_skipped:
        return False
    return bool(SKIP_RE.match(tag))


def probe_one(
    shim: Path,
    repo: str,
    rev: str,
    tag: str,
    matched: list[dict],
    prefix_mib: int,
) -> dict:
    for attempt_mib in (prefix_mib, max(prefix_mib * 2, 32)):
        nbytes = attempt_mib * 1024 * 1024
        with tempfile.TemporaryDirectory(prefix="xellm_probe_") as td:
            args = [str(shim)]
            files_meta = []
            try:
                for idx, it in enumerate(matched):
                    sz = int(it["size"])
                    take = min(sz, nbytes)
                    data = fetch_prefix(repo, rev, it["path"], take)
                    pfile = Path(td) / f"shard_{idx}.gguf"
                    pfile.write_bytes(data)
                    args.extend([str(pfile), str(sz)])
                    oid = (it.get("lfs") or {}).get("oid") or it.get("oid", "")
                    files_meta.append({"path": it["path"], "size": sz, "sha256": oid})
            except Exception as exc:
                return {"repo": repo, "rev": rev, "variant": tag, "status": "FETCH_ERR", "reason": str(exc), "files": files_meta}

            res = subprocess.run(args, capture_output=True, text=True)
            if res.returncode == 0:
                return {"repo": repo, "rev": rev, "variant": tag, "status": "PASS", "reason": "", "files": files_meta}
            reason = (res.stderr or res.stdout).strip().replace("\n", " ")
            if attempt_mib == prefix_mib and any(k in reason.lower() for k in ("trunc", "eof", "short", "out of bounds", "header")):
                continue
            return {"repo": repo, "rev": rev, "variant": tag, "status": "FAIL", "reason": reason, "files": files_meta}
    return {"repo": repo, "rev": rev, "variant": tag, "status": "FAIL", "reason": "unknown", "files": []}


def c_ident(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def emit_c_blocks(results: list[dict]) -> str:
    lines: list[str] = []
    for r in results:
        if r["status"] != "PASS":
            continue
        sym = f"{c_ident(r['repo'].split('/')[-1])}_{c_ident(r['variant'])}"
        lines.append(f"static const hf_file_spec {sym}[] = {{")
        for f in r["files"]:
            lines.append(
                f'    {{"{f["path"]}", UINT64_C({f["size"]}),\n     "{f["sha256"]}"}},'
            )
        lines.append("};")
        lines.append(f'/* VARIANT("{r["variant"]}", {sym}), */')
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", help="Ad-hoc HF repo (owner/name)")
    ap.add_argument("--rev", default="main", help="Revision for --repo (default: main)")
    ap.add_argument("--variant", action="append", default=[], help="Variant tag to check (repeatable)")
    ap.add_argument("--all", action="store_true", help="Also check already-enabled catalog variants")
    ap.add_argument("--include-skipped", action="store_true", help="Also probe BF16/F16/<4-bit variants")
    ap.add_argument("--prefix-mib", type=int, default=16, help="Initial prefix bytes in MiB (default: 16)")
    ap.add_argument("--jobs", type=int, default=4, help="Concurrent probe workers (default: 4)")
    ap.add_argument("--json", dest="json_out", help="Write full results JSON to path")
    ap.add_argument("--emit-c", action="store_true", help="Emit C hf_file_spec blocks for PASS entries")
    args = ap.parse_args()

    shim = ensure_probe_bin()
    tasks: list[tuple[str, str, str, list[dict]]] = []

    if args.repo:
        tree = fetch_json(f"https://huggingface.co/api/models/{args.repo}/tree/{args.rev}?recursive=true")
        files = [x for x in tree if isinstance(x, dict) and x.get("type") == "file"]
        tags = args.variant
        if not tags:
            seen = set()
            for it in files:
                p = it["path"]
                base = p.split("/")[-1]
                if not base.lower().endswith(".gguf") or any(k in base.lower() for k in ("mmproj", "dspark", "mtp-", "imatrix")):
                    continue
                m = re.search(r"[-.]([^-.]+?)(?:-\d{5}-of-\d{5})?\.gguf$", base)
                if m and m.group(1) not in seen:
                    seen.add(m.group(1))
                    tags.append(m.group(1))
        print(f"=== {args.repo} @ {args.rev[:9]} ===")
        for tag in tags:
            if should_skip(tag, args.include_skipped):
                print(f"  {tag:14s}: SKIP (unsupported family)")
                continue
            matched = match_variant(files, tag)
            if not matched:
                print(f"  {tag:14s}: NOT FOUND")
                continue
            tasks.append((args.repo, args.rev, tag, matched))
    else:
        entries = parse_catalog(ROOT / "src/hf/catalog.c")
        for ent in entries:
            repo, rev = ent["repo"], ent["commit"]
            wanted = [
                tag for tag, is_dis in ent["variants"]
                if (args.all or is_dis) and (not args.variant or tag in args.variant)
            ]
            if not wanted:
                continue
            to_probe = [t for t in wanted if not should_skip(t, args.include_skipped)]
            skipped = [t for t in wanted if should_skip(t, args.include_skipped)]
            print(f"=== {repo} @ {rev[:9]} (probe={len(to_probe)}, skip={len(skipped)}) ===")
            if not to_probe:
                continue
            tree = fetch_json(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true")
            files = [x for x in tree if isinstance(x, dict) and x.get("type") == "file"]
            for tag in to_probe:
                matched = match_variant(files, tag)
                if not matched:
                    print(f"  {tag:14s}: NOT FOUND")
                    continue
                tasks.append((repo, rev, tag, matched))

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = {
            ex.submit(probe_one, shim, repo, rev, tag, matched, args.prefix_mib): (repo, rev, tag)
            for repo, rev, tag, matched in tasks
        }
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            extra = f" ({res['reason']})" if res["reason"] else ""
            print(f"  [{res['status']:4s}] {res['repo']} : {res['variant']} ({len(res['files'])} shard(s)){extra}", flush=True)

    results.sort(key=lambda r: (r["repo"], r["variant"]))
    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_fail = sum(1 for r in results if r["status"] != "PASS")
    print(f"\nSummary: {n_pass} PASS, {n_fail} FAIL/ERR")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {args.json_out}")
    if args.emit_c:
        print("\n" + emit_c_blocks(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
