#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Record an interactive xellm PTY session to an asciinema v2 .cast file."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pty
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import termios
import time
from pathlib import Path


def set_winsize(fd: int, rows: int, cols: int) -> None:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def make_clipboard_shim(img_path: Path) -> Path:
    shim_dir = Path(tempfile.mkdtemp(prefix="xellm-clip-shim-"))
    img_abs = str(img_path.resolve())
    wl_paste = shim_dir / "wl-paste"
    wl_paste.write_text(
        f"""#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    --list-types) printf 'image/png\\n'; exit 0 ;;
  esac
done
cat "{img_abs}"
""",
        encoding="utf-8",
    )
    wl_paste.chmod(wl_paste.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    xclip = shim_dir / "xclip"
    xclip.write_text(
        f"""#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    TARGETS) printf 'image/png\\n'; exit 0 ;;
  esac
done
cat "{img_abs}"
""",
        encoding="utf-8",
    )
    xclip.chmod(xclip.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Record a scripted PTY session to .cast (asciinema v2).")
    ap.add_argument("-o", "--out", required=True, help="Output .cast path")
    ap.add_argument("--cols", type=int, default=130)
    ap.add_argument("--rows", type=int, default=35)
    ap.add_argument("--cwd", default=None, help="Working directory for the child command")
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    ap.add_argument("--clipboard-image", default=None, help="PNG file served to wl-paste/xclip shim")
    ap.add_argument("--step", action="append", default=[], help="User input line to type at each prompt")
    ap.add_argument("--type-ms", type=float, default=32.0, help="Delay per typed char in ms")
    ap.add_argument("--pause-before", type=float, default=0.8, help="Pause before typing each step (s)")
    ap.add_argument("--pause-end", type=float, default=1.2, help="Final hold before quitting (s)")
    ap.add_argument("--timeout", type=float, default=180.0, help="Max total recording duration (s)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command after --")
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("provide command after --")

    env = os.environ.copy()
    env["TERM"] = "xterm-256color"
    env["TERM_PROGRAM"] = "ghostty"
    env["XELLM_IMAGE_PROTOCOL"] = "kitty"
    env["COLORTERM"] = "truecolor"
    env["COLUMNS"] = str(args.cols)
    env["LINES"] = str(args.rows)

    shim_dir: Path | None = None
    if args.clipboard_image:
        shim_dir = make_clipboard_shim(Path(args.clipboard_image))
        env["PATH"] = f"{shim_dir}:{env.get('PATH', '')}"
        env["WAYLAND_DISPLAY"] = env.get("WAYLAND_DISPLAY", "wayland-0")

    master_fd, slave_fd = pty.openpty()
    set_winsize(slave_fd, args.rows, args.cols)

    proc = subprocess.Popen(
        cmd,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        cwd=args.cwd,
        env=env,
        preexec_fn=os.setsid,
        close_fds=True,
    )
    os.close(slave_fd)

    osc11_reply = (
        b"\x1b]11;rgb:ffff/ffff/ffff\x07"
        if args.theme == "light"
        else b"\x1b]11;rgb:0d0d/1111/1717\x07"
    )
    # Prompt marker emitted by xellm chat: "▶ " (UTF-8 \xe2\x96\xb6 + space)
    prompt_marker = "\u25b6 ".encode("utf-8")

    events: list[tuple[float, str, str]] = []
    t0 = time.monotonic()
    tail_buf = bytearray()
    prompt_count = 0
    step_idx = 0
    last_data_t = t0
    waiting_to_type = False
    ready_since = 0.0
    typing_queue = bytearray()
    next_type_t = 0.0
    sent_quit = False
    after_key_wait = False

    def write_child(data: bytes) -> None:
        try:
            os.write(master_fd, data)
        except OSError:
            pass

    try:
        while True:
            now = time.monotonic()
            if now - t0 > args.timeout:
                break

            rlist, _, _ = select.select([master_fd], [], [], 0.015)
            now = time.monotonic()

            if rlist:
                try:
                    chunk = os.read(master_fd, 16384)
                except OSError:
                    break
                if not chunk:
                    break
                last_data_t = now

                # Answer OSC 11 background queries transparently
                if b"\x1b]11;?" in chunk:
                    write_child(osc11_reply)
                if b"\x1b[6n" in chunk:
                    write_child(b"\x1b[1;1R")

                # Strip raw OSC 11 query bytes from recorded output
                clean = chunk.replace(b"\x1b]11;?\x07", b"").replace(b"\x1b]11;?\x1b\\", b"")
                if clean:
                    events.append((now - t0, "o", clean.decode("utf-8", errors="replace")))
                    tail_buf.extend(clean)
                    if len(tail_buf) > 4096:
                        del tail_buf[:-4096]
                    if (prompt_marker in clean or after_key_wait) and not typing_queue:
                        waiting_to_type = True
                        ready_since = now

            # Feed next typed character if typing
            if typing_queue and now >= next_type_t:
                ch = bytes([typing_queue.pop(0)])
                write_child(ch)
                if ch == b"\r":
                    waiting_to_type = False
                else:
                    next_type_t = now + (args.type_ms / 1000.0)

            # Trigger next scripted step once prompt has settled
            if waiting_to_type and not typing_queue:
                settle = args.pause_before if step_idx < len(args.step) else args.pause_end
                if (now - last_data_t) >= 0.35 and (now - ready_since) >= settle:
                    if after_key_wait or prompt_marker in tail_buf[-160:]:
                        after_key_wait = False
                        if step_idx < len(args.step):
                            line = args.step[step_idx]
                            step_idx += 1
                            print(f"[record] t={now - t0:.1f}s step {step_idx}/{len(args.step)}: {line}", file=sys.stderr, flush=True)
                            if line.upper() == "<CTRL-O>":
                                events.append((now - t0, "k", "Ctrl+O"))
                                write_child(b"\x0f")
                                after_key_wait = True
                                waiting_to_type = True
                                ready_since = now
                                last_data_t = now
                            elif line.upper().startswith("<WAIT "):
                                try:
                                    wsec = float(line[6:-1].strip())
                                except ValueError:
                                    wsec = 1.5
                                after_key_wait = True
                                waiting_to_type = True
                                ready_since = now + wsec
                                last_data_t = now
                            else:
                                typing_queue.extend(line.encode("utf-8") + b"\r")
                                next_type_t = now
                                waiting_to_type = False
                        elif not sent_quit:
                            sent_quit = True
                            typing_queue.extend(b"/quit\r")
                            next_type_t = now
                            waiting_to_type = False

            if proc.poll() is not None and not rlist:
                break
    finally:
        try:
            os.close(master_fd)
        except OSError:
            pass
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        if shim_dir is not None:
            shutil.rmtree(shim_dir, ignore_errors=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "version": 2,
        "width": args.cols,
        "height": args.rows,
        "timestamp": int(time.time()),
        "env": {"TERM": "xterm-256color"},
    }
    with out_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for ts, kind, text in events:
            f.write(json.dumps([round(ts, 4), kind, text]) + "\n")

    dur = events[-1][0] if events else 0.0
    print(f"Recorded {len(events)} chunks ({dur:.2f}s) -> {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
