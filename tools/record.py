#!/usr/bin/env python3
"""
tools/record.py — Headless terminal recorder and MP4 video generator.

Captures terminal output via a pseudo-terminal (PTY), feeds it into a
headless terminal emulator (pyte), renders framebuffers with Pillow,
and streams raw RGB frames into FFmpeg to produce an H.264 MP4.
"""

import sys
import os

# Self-bootstrap using 'uv' if dependencies are missing
try:
    import pyte
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    import shutil
    import subprocess
    if os.environ.get("_RECORD_BOOTSTRAPPED"):
        sys.stderr.write("Error: 'pyte' and 'pillow' could not be loaded even after bootstrapping.\n")
        sys.exit(1)
    if shutil.which("uv"):
        env = dict(os.environ)
        env["_RECORD_BOOTSTRAPPED"] = "1"
        args = ["uv", "run", "--with", "pyte", "--with", "pillow", "python3", os.path.abspath(__file__)] + sys.argv[1:]
        sys.exit(subprocess.call(args, env=env))
    else:
        sys.stderr.write("Error: 'pyte' and 'pillow' packages are required.\n"
                         "Install them or install 'uv'.\n")
        sys.exit(1)

import argparse
import codecs
import fcntl
import math
import pty
import select
import struct
import subprocess
import termios
import time

THEMES = {
    "dark": {
        "bg": (26, 27, 38),          # Tokyo Night / Catppuccin deep background
        "fg": (205, 214, 244),        # Crisp soft white
        "bar_bg": (20, 20, 28),
        "bar_border": (40, 42, 54),
        "bar_text": (130, 135, 150),
        "cursor": (245, 245, 245),
        "palette": {
            "black": (69, 71, 90),
            "red": (243, 139, 168),
            "green": (166, 227, 161),
            "brown": (249, 226, 175),
            "yellow": (249, 226, 175),
            "blue": (137, 180, 250),
            "magenta": (203, 166, 247),
            "cyan": (148, 226, 213),
            "white": (186, 194, 222),
            "brightblack": (88, 91, 112),
            "brightred": (243, 139, 168),
            "brightgreen": (166, 227, 161),
            "brightbrown": (249, 226, 175),
            "brightyellow": (249, 226, 175),
            "brightblue": (137, 180, 250),
            "brightmagenta": (203, 166, 247),
            "bfightmagenta": (203, 166, 247),
            "brightcyan": (148, 226, 213),
            "brightwhite": (255, 255, 255),
        }
    },
    "light": {
        "bg": (250, 250, 250),
        "fg": (36, 41, 47),
        "bar_bg": (235, 237, 240),
        "bar_border": (210, 215, 220),
        "bar_text": (100, 105, 115),
        "cursor": (36, 41, 47),
        "palette": {
            "black": (36, 41, 47),
            "red": (207, 34, 46),
            "green": (17, 99, 41),
            "brown": (148, 86, 0),
            "yellow": (148, 86, 0),
            "blue": (9, 105, 218),
            "magenta": (130, 80, 223),
            "cyan": (27, 127, 153),
            "white": (209, 217, 224),
            "brightblack": (101, 109, 118),
            "brightred": (207, 34, 46),
            "brightgreen": (17, 99, 41),
            "brightbrown": (148, 86, 0),
            "brightyellow": (148, 86, 0),
            "brightblue": (9, 105, 218),
            "brightmagenta": (130, 80, 223),
            "bfightmagenta": (130, 80, 223),
            "brightcyan": (27, 127, 153),
            "brightwhite": (255, 255, 255),
        }
    }
}


def parse_color(color_str, is_bg, theme, bold=False):
    if not color_str or color_str == "default":
        return theme["bg"] if is_bg else theme["fg"]

    if len(color_str) == 6:
        try:
            r = int(color_str[0:2], 16)
            g = int(color_str[2:4], 16)
            b = int(color_str[4:6], 16)
            return (r, g, b)
        except ValueError:
            pass

    name = color_str.lower()
    if not is_bg and bold and not name.startswith("bright") and f"bright{name}" in theme["palette"]:
        name = f"bright{name}"
    if name in theme["palette"]:
        return theme["palette"][name]

    return theme["bg"] if is_bg else theme["fg"]


def record_pty(cmd, cols, rows, theme_name):
    """Run command in a pseudo-terminal and record chunks with timestamps."""
    master_fd, slave_fd = pty.openpty()

    # Configure terminal size
    winsize = struct.pack("HHHH", rows, cols, 0, 0)
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsize)

    # Spawn child process attached to slave
    env = dict(os.environ)
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    env["COLUMNS"] = str(cols)
    env["LINES"] = str(rows)
    env["COLORFGBG"] = "15;0" if theme_name == "dark" else "0;15"

    pid = os.fork()
    if pid == 0:
        os.close(master_fd)
        os.setsid()
        fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
        for fd in (0, 1, 2):
            os.dup2(slave_fd, fd)
        if slave_fd > 2:
            os.close(slave_fd)
        os.execvp(cmd[0], cmd)

    os.close(slave_fd)
    fl = fcntl.fcntl(master_fd, fcntl.F_GETFL)
    fcntl.fcntl(master_fd, fcntl.F_SETFL, fl | os.O_NONBLOCK)

    events = []
    t0 = time.monotonic()
    child_alive = True

    while True:
        if child_alive:
            wpid, _ = os.waitpid(pid, os.WNOHANG)
            if wpid != 0:
                child_alive = False

        r, _, _ = select.select([master_fd], [], [], 0.02)
        if master_fd in r:
            try:
                chunk = os.read(master_fd, 65536)
                if not chunk:
                    if not child_alive:
                        break
                else:
                    events.append((time.monotonic() - t0, chunk))
                    # Respond to OSC 11 queries immediately
                    if b"\x1b]11;?" in chunk:
                        resp = b"\x1b]11;rgb:1a1a/1b1b/2626\x07" if theme_name == "dark" else b"\x1b]11;rgb:fafa/fafa/fafa\x07"
                        os.write(master_fd, resp)
            except OSError:
                if not child_alive:
                    break
        elif not child_alive:
            break

    os.close(master_fd)
    return events


def render_screen(screen, theme, font, font_bold, font_fallback, font_title, char_w, char_h,
                  cols, rows, pad_x, pad_y, top_bar, decor, title_text, width, height):
    """Render a single pyte screen into an RGB Pillow Image."""
    img = Image.new("RGB", (width, height), theme["bg"])
    draw = ImageDraw.Draw(img)

    # Optional top bar decoration
    if decor:
        draw.rectangle([0, 0, width, top_bar], fill=theme["bar_bg"])
        draw.line([(0, top_bar), (width, top_bar)], fill=theme["bar_border"], width=1)
        # Window buttons
        draw.ellipse([pad_x, 11, pad_x + 12, 23], fill=(255, 95, 86))
        draw.ellipse([pad_x + 20, 11, pad_x + 32, 23], fill=(255, 189, 46))
        draw.ellipse([pad_x + 40, 11, pad_x + 52, 23], fill=(39, 201, 63))
        if title_text:
            tw = font_title.getlength(title_text)
            tx = max(pad_x + 60, (width - tw) / 2)
            draw.text((tx, 9), title_text, font=font_title, fill=theme["bar_text"])

    grid_y_offset = top_bar + pad_y if decor else pad_y

    # Render character grid
    theme_bg = theme["bg"]
    for row in range(rows):
        line = screen.buffer[row]
        ry = grid_y_offset + row * char_h
        for col in range(cols):
            char = line[col]
            rx = pad_x + col * char_w

            # Resolve fg & bg colors
            fg_col = parse_color(char.fg, False, theme, char.bold)
            bg_col = parse_color(char.bg, True, theme)

            if char.reverse:
                fg_col, bg_col = bg_col, fg_col

            # Draw cell background if distinct from frame background
            if bg_col != theme_bg:
                draw.rectangle([rx, ry, rx + char_w, ry + char_h], fill=bg_col)

            # Draw glyph
            data = char.data
            if data and data != ' ':
                chosen_font = font_bold if char.bold else font
                if font_fallback and data in ("⧖", "⧗"):
                    chosen_font = font_fallback
                draw.text((rx, ry + 1), data, font=chosen_font, fill=fg_col)

            if char.underscore:
                draw.line([(rx, ry + char_h - 2), (rx + char_w, ry + char_h - 2)], fill=fg_col, width=1)

    # Render cursor if visible
    if not screen.cursor.hidden:
        cx, cy = screen.cursor.x, screen.cursor.y
        if 0 <= cx < cols and 0 <= cy < rows:
            rx = pad_x + cx * char_w
            ry = grid_y_offset + cy * char_h
            # Draw subtle block cursor
            draw.rectangle([rx, ry + char_h - 4, rx + char_w, ry + char_h - 1], fill=theme["cursor"])

    return img


def find_default_fonts():
    """Locate DejaVuSansMono or fallback monospace TrueType fonts on the system."""
    candidates = [
        ("/usr/share/fonts/TTF/DejaVuSansMono.ttf", "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        ("/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf", "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf"),
    ]
    reg, bld = None, None
    for regular, bold in candidates:
        if os.path.isfile(regular) and os.path.isfile(bold):
            reg, bld = regular, bold
            break

    fallback_candidates = [
        "/usr/share/fonts/noto/NotoSansMath-Regular.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
        "/usr/share/fonts/noto/NotoSansSymbols2-Regular.ttf",
    ]
    fb = None
    for p in fallback_candidates:
        if os.path.isfile(p):
            fb = p
            break

    return reg, bld, fb


def main():
    parser = argparse.ArgumentParser(
        description="Record a terminal command output into an MP4 video headlessly."
    )
    parser.add_argument("-o", "--out", default="output.mp4", help="Output MP4 file path")
    parser.add_argument("--fps", type=int, default=20, help="Video framerate (default: 20)")
    parser.add_argument("--cols", type=int, default=100, help="Terminal columns (default: 100)")
    parser.add_argument("--rows", type=int, default=36, help="Terminal rows (default: 36)")
    parser.add_argument("--theme", choices=["dark", "light"], default="light", help="Color theme (default: light)")
    parser.add_argument("--dark", action="store_const", const="dark", dest="theme", help="Shorthand for --theme dark")
    parser.add_argument("--light", action="store_const", const="light", dest="theme", help="Shorthand for --theme light")
    parser.add_argument("--hold", type=float, default=2.0, help="Seconds to hold final screen (default: 2.0)")
    parser.add_argument("--title", default=None, help="Window title text")
    parser.add_argument("--no-decor", action="store_true", help="Omit window chrome top bar")
    parser.add_argument("--font-size", type=int, default=18, help="Terminal font point size (default: 18)")
    parser.add_argument("--font", default=None, help="Custom regular monospace TTF font path")
    parser.add_argument("--font-bold", default=None, help="Custom bold monospace TTF font path")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command and arguments to execute")

    args = parser.parse_args()

    # Extract command arguments
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("No command specified to run. Usage: tools/record.py [options] -- <command> [args...]")

    # Forward theme to lfmolith debug if not explicitly provided
    if len(cmd) >= 2 and os.path.basename(cmd[0]) == "lfmolith" and cmd[1] == "debug":
        if not any(arg.startswith("--theme") or arg in ("--light", "--dark", "--no-light") for arg in cmd):
            cmd = list(cmd) + [f"--theme={args.theme}"]

    # Resolve fonts
    font_reg, font_bld, font_fb = find_default_fonts()
    font_path = args.font or font_reg
    font_bold_path = args.font_bold or font_bld
    if not font_path or not os.path.isfile(font_path):
        sys.exit(f"Error: monospace TTF font not found. Please provide --font.")
    if not font_bold_path or not os.path.isfile(font_bold_path):
        font_bold_path = font_path

    pt = args.font_size
    font = ImageFont.truetype(font_path, pt)
    font_bold = ImageFont.truetype(font_bold_path, pt)
    font_fallback = ImageFont.truetype(font_fb, pt) if font_fb else None
    font_title = ImageFont.truetype(font_path, max(12, int(pt * 0.72)))

    # Metrics
    char_w = 11 if pt == 18 else int(math.ceil(font.getlength("M")))
    ascent, descent = font.getmetrics()
    char_h = max(24, ascent + descent + 2)

    pad_x = 20
    pad_y = 16
    decor = not args.no_decor
    top_bar = 34 if decor else 0

    width = args.cols * char_w + pad_x * 2
    height = args.rows * char_h + pad_y * 2 + top_bar

    # Ensure even dimensions for libx264
    if width % 2 != 0: width += 1
    if height % 2 != 0: height += 1

    theme = THEMES[args.theme]
    title_text = args.title or " ".join([os.path.basename(cmd[0])] + cmd[1:])

    print(f"[record] Executing: {' '.join(cmd)}")
    print(f"[record] Canvas: {width}x{height} ({args.cols}x{args.rows} cells), Theme: {args.theme}")

    events = record_pty(cmd, args.cols, args.rows, args.theme)
    if not events:
        sys.exit("Error: No terminal output captured from command.")

    duration = events[-1][0]
    total_time = duration + args.hold
    fps = args.fps
    total_frames = max(1, int(math.ceil(total_time * fps)))
    print(f"[record] Captured {len(events)} events in {duration:.2f}s. Total frames to render: {total_frames} ({total_time:.2f}s @ {fps}fps)")

    # Prepare FFmpeg rawvideo encoder pipeline
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        args.out
    ]

    ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Pyte terminal screen simulation
    screen = pyte.Screen(args.cols, args.rows)
    stream = pyte.Stream(screen)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    event_idx = 0
    cached_frame_bytes = None
    screen_dirty = True

    t_start = time.time()
    for frame_i in range(total_frames):
        current_sim_time = frame_i / fps

        # Feed events up to current simulation time
        while event_idx < len(events) and events[event_idx][0] <= current_sim_time:
            text = decoder.decode(events[event_idx][1])
            if text:
                stream.feed(text)
                screen_dirty = True
            event_idx += 1

        if frame_i == total_frames - 1:
            tail = decoder.decode(b"", final=True)
            if tail:
                stream.feed(tail)
                screen_dirty = True

        if screen_dirty or cached_frame_bytes is None:
            img = render_screen(
                screen, theme, font, font_bold, font_fallback, font_title,
                char_w, char_h, args.cols, args.rows,
                pad_x, pad_y, top_bar, decor, title_text,
                width, height
            )
            cached_frame_bytes = img.tobytes()
            screen_dirty = False

        ffmpeg_proc.stdin.write(cached_frame_bytes)

    ffmpeg_proc.stdin.close()
    stderr = ffmpeg_proc.stderr.read()
    ffmpeg_proc.wait()

    if ffmpeg_proc.returncode != 0:
        sys.stderr.write(stderr.decode("utf-8", errors="replace"))
        sys.exit(f"Error: ffmpeg exited with code {ffmpeg_proc.returncode}")

    t_elapsed = time.time() - t_start
    size_bytes = os.path.getsize(args.out)
    max_bytes = int(1.90 * 1024 * 1024)  # Strictly under 2MB

    if size_bytes > max_bytes:
        tmp_out = args.out + ".opt.mp4"
        target_kbps = max(100, int((1.65 * 8 * 1024) / total_time))
        opt_cmd = [
            "ffmpeg", "-y", "-i", args.out,
            "-vf", "scale='min(iw,960)':-2:flags=lanczos",
            "-c:v", "libx264",
            "-crf", "25",
            "-b:v", f"{target_kbps}k",
            "-maxrate", f"{int(target_kbps * 1.3)}k",
            "-bufsize", f"{int(target_kbps * 2)}k",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            tmp_out
        ]
        res = subprocess.run(opt_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and os.path.exists(tmp_out):
            os.replace(tmp_out, args.out)

    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[record] Encoded: {args.out} ({size_mb:.2f} MiB in {t_elapsed:.2f}s, {total_frames / t_elapsed:.1f} fps)")


if __name__ == "__main__":
    main()
