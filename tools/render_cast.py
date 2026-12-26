#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pyte>=0.8.2",
#     "pillow>=10.4.0",
# ]
# ///
"""Render an asciinema v2 .cast file to crisp H.264 .mp4 (and optional .png stills)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pyte
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Ghostty "GitHub Light Default" (/usr/share/ghostty/themes/GitHub Light Default)
GH_LIGHT_BG = (255, 255, 255)
GH_LIGHT_FG = (31, 35, 40)
GH_LIGHT_ANSI = {
    "black": (36, 41, 47),
    "red": (207, 34, 46),
    "green": (17, 99, 41),
    "brown": (77, 45, 0),
    "yellow": (77, 45, 0),
    "blue": (9, 105, 218),
    "magenta": (130, 80, 223),
    "cyan": (27, 124, 131),
    "white": (110, 119, 129),
    "brightblack": (87, 96, 106),
    "brightred": (164, 14, 38),
    "brightgreen": (26, 127, 55),
    "brightbrown": (99, 60, 1),
    "brightyellow": (99, 60, 1),
    "brightblue": (33, 139, 255),
    "brightmagenta": (164, 117, 249),
    "brightcyan": (49, 146, 170),
    "brightwhite": (140, 149, 159),
}

# Build 256-color table (Ghostty GitHub Light Default 16 + 6x6x6 cube + 24 grayscale)
ANSI16_IDX = [
    (36, 41, 47), (207, 34, 46), (17, 99, 41), (77, 45, 0),
    (9, 105, 218), (130, 80, 223), (27, 124, 131), (110, 119, 129),
    (87, 96, 106), (164, 14, 38), (26, 127, 55), (99, 60, 1),
    (33, 139, 255), (164, 117, 249), (49, 146, 170), (140, 149, 159),
]


def color256(n: int) -> tuple[int, int, int]:
    if n < 16:
        return ANSI16_IDX[n]
    if n < 232:
        n -= 16
        r, g, b = n // 36, (n // 6) % 6, n % 6
        lut = (0, 95, 135, 175, 215, 255)
        return (lut[r], lut[g], lut[b])
    v = 8 + (n - 232) * 10
    return (v, v, v)


@dataclass
class PlacedImage:
    img: Image.Image
    col: int
    row: int
    cols: int
    rows: int
    resized: Image.Image | None = None


class TrueColorScreen(pyte.Screen):
    """pyte.Screen extended with 24-bit truecolor, dim, and Kitty/Ghostty inline images."""

    def __init__(self, columns: int, lines: int) -> None:
        self._dim = False
        self.images: list[PlacedImage] = []
        super().__init__(columns, lines)

    def reset(self) -> None:
        super().reset()
        self._dim = False
        if hasattr(self, "images"):
            self.images.clear()

    def index(self) -> None:
        top, bottom = self.margins or pyte.screens.Margins(0, self.lines - 1)
        scrolled = (self.cursor.y == bottom)
        super().index()
        if scrolled:
            kept: list[PlacedImage] = []
            for pi in self.images:
                pi.row -= 1
                if pi.row + pi.rows > 0:
                    kept.append(pi)
            self.images = kept

    def erase_in_display(self, how: int = 0, *args: object, **kwargs: object) -> None:
        super().erase_in_display(how, *args, **kwargs)
        if how in (2, 3):
            self.images.clear()
        elif how == 0:
            self.images = [pi for pi in self.images if pi.row < self.cursor.y]

    def add_kitty_image(self, png_bytes: bytes, cols: int, rows: int) -> None:
        try:
            im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        except Exception:
            return
        self.images.append(PlacedImage(im, self.cursor.x, self.cursor.y, max(1, cols), max(1, rows)))

    def select_graphic_rendition(self, *attrs: int) -> None:
        if not attrs:
            attrs = (0,)
        i = 0
        n = len(attrs)
        replace: dict[str, object] = {}
        while i < n:
            a = attrs[i]
            if a == 0:
                replace = {
                    "fg": "default", "bg": "default", "bold": False,
                    "italics": False, "underscore": False, "strikethrough": False,
                    "reverse": False, "blink": False,
                }
                self._dim = False
                i += 1
            elif a == 1:
                replace["bold"] = True
                i += 1
            elif a == 2:
                self._dim = True
                replace["blink"] = True  # repurpose unused blink flag to carry dim per-cell
                i += 1
            elif a == 3:
                replace["italics"] = True
                i += 1
            elif a == 4:
                replace["underscore"] = True
                i += 1
            elif a == 7:
                replace["reverse"] = True
                i += 1
            elif a == 9:
                replace["strikethrough"] = True
                i += 1
            elif a == 22:
                replace["bold"] = False
                self._dim = False
                replace["blink"] = False
                i += 1
            elif a == 23:
                replace["italics"] = False
                i += 1
            elif a == 24:
                replace["underscore"] = False
                i += 1
            elif a == 27:
                replace["reverse"] = False
                i += 1
            elif a == 29:
                replace["strikethrough"] = False
                i += 1
            elif 30 <= a <= 37:
                replace["fg"] = list(GH_LIGHT_ANSI.keys())[a - 30] if False else (
                    ("black", "red", "green", "brown", "blue", "magenta", "cyan", "white")[a - 30]
                )
                i += 1
            elif a == 39:
                replace["fg"] = "default"
                i += 1
            elif 40 <= a <= 47:
                replace["bg"] = ("black", "red", "green", "brown", "blue", "magenta", "cyan", "white")[a - 40]
                i += 1
            elif a == 49:
                replace["bg"] = "default"
                i += 1
            elif 90 <= a <= 97:
                replace["fg"] = (
                    "brightblack", "brightred", "brightgreen", "brightbrown",
                    "brightblue", "brightmagenta", "brightcyan", "brightwhite"
                )[a - 90]
                i += 1
            elif 100 <= a <= 107:
                replace["bg"] = (
                    "brightblack", "brightred", "brightgreen", "brightbrown",
                    "brightblue", "brightmagenta", "brightcyan", "brightwhite"
                )[a - 100]
                i += 1
            elif a in (38, 48) and i + 1 < n:
                key = "fg" if a == 38 else "bg"
                mode = attrs[i + 1]
                if mode == 5 and i + 2 < n:
                    r, g, b = color256(attrs[i + 2])
                    replace[key] = f"{r:02x}{g:02x}{b:02x}"
                    i += 3
                elif mode == 2 and i + 4 < n:
                    r, g, b = attrs[i + 2], attrs[i + 3], attrs[i + 4]
                    replace[key] = f"{r:02x}{g:02x}{b:02x}"
                    i += 5
                else:
                    i += 1
            else:
                i += 1
        if replace:
            self.cursor.attrs = self.cursor.attrs._replace(**replace)


class KittyStreamFilter:
    """Intercepts Kitty/Ghostty APC graphics sequences (\\x1b_G...\\x1b\\\\) before feeding pyte."""

    def __init__(self, screen: TrueColorScreen, stream: pyte.Stream) -> None:
        self.screen = screen
        self.stream = stream
        self._buf = ""
        self._in_apc = False
        self._apc_buf = ""
        self._b64_chunks: list[str] = []
        self._cols = 0
        self._rows = 0

    def _handle_apc(self, body: str) -> None:
        if not body.startswith("G"):
            return
        rest = body[1:]
        if ";" in rest:
            hdr, payload = rest.split(";", 1)
        else:
            hdr, payload = rest, ""
        params = {}
        for kv in hdr.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                params[k] = v
        if "c" in params:
            try:
                self._cols = int(params["c"])
            except ValueError:
                pass
        if "r" in params:
            try:
                self._rows = int(params["r"])
            except ValueError:
                pass
        if payload:
            self._b64_chunks.append(payload)
        if params.get("m", "0") == "0":
            raw_b64 = "".join(self._b64_chunks)
            self._b64_chunks.clear()
            try:
                png = base64.b64decode(raw_b64)
                self.screen.add_kitty_image(png, self._cols, self._rows)
            except Exception:
                pass

    def feed(self, data: str) -> None:
        self._buf += data
        while self._buf:
            if not self._in_apc:
                idx = self._buf.find("\x1b_")
                if idx == -1:
                    if self._buf.endswith("\x1b"):
                        self.stream.feed(self._buf[:-1])
                        self._buf = "\x1b"
                    else:
                        self.stream.feed(self._buf)
                        self._buf = ""
                    break
                if idx > 0:
                    self.stream.feed(self._buf[:idx])
                self._buf = self._buf[idx + 2 :]
                self._in_apc = True
                self._apc_buf = ""
            else:
                end = self._buf.find("\x1b\\")
                if end == -1:
                    if self._buf.endswith("\x1b"):
                        self._apc_buf += self._buf[:-1]
                        self._buf = "\x1b"
                    else:
                        self._apc_buf += self._buf
                        self._buf = ""
                    break
                self._apc_buf += self._buf[:end]
                self._buf = self._buf[end + 2 :]
                self._in_apc = False
                self._handle_apc(self._apc_buf)
                self._apc_buf = ""


def resolve_rgb(val: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if not val or val == "default":
        return default
    if val in GH_LIGHT_ANSI:
        return GH_LIGHT_ANSI[val]
    if len(val) == 6:
        try:
            return (int(val[0:2], 16), int(val[2:4], 16), int(val[4:6], 16))
        except ValueError:
            pass
    return default


def blend(c1: tuple[int, int, int], c2: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    return (
        int(c1[0] * alpha + c2[0] * (1.0 - alpha)),
        int(c1[1] * alpha + c2[1] * (1.0 - alpha)),
        int(c1[2] * alpha + c2[2] * (1.0 - alpha)),
    )


def draw_special_glyph(
    draw: ImageDraw.ImageDraw, ch: str, x: int, y: int, cw: int, ch_h: int, fg: tuple[int, int, int]
) -> bool:
    """Pixel-aligned vector drawing for block & box-drawing glyphs (zero font gaps)."""
    x1, y1 = x + cw - 1, y + ch_h - 1
    cx = x + cw // 2
    cy = y + ch_h // 2
    t = max(2, cw // 9)

    if ch == "█":
        draw.rectangle([x, y, x1, y1], fill=fg)
        return True
    if ch == "▀":
        draw.rectangle([x, y, x1, cy], fill=fg)
        return True
    if ch == "▄":
        draw.rectangle([x, cy, x1, y1], fill=fg)
        return True
    if ch == "▌":
        draw.rectangle([x, y, cx, y1], fill=fg)
        return True
    if ch == "▐":
        draw.rectangle([cx, y, x1, y1], fill=fg)
        return True
    # Vertical eighths ▁..▇ (used by xellm's pp progress bar)
    if "▁" <= ch <= "▇":
        frac = (ord(ch) - ord("▁") + 1) / 8.0
        bh = max(1, int(round(ch_h * frac)))
        draw.rectangle([x, y + ch_h - bh, x1, y1], fill=fg)
        return True
    # Horizontal left eighths ▉..▏ (used by xellm's memory bar)
    if "\u2589" <= ch <= "\u258f":
        frac = (ord("\u2590") - ord(ch)) / 8.0
        bw = max(1, int(round(cw * frac)))
        draw.rectangle([x, y, x + bw - 1, y1], fill=fg)
        return True
    if ch == "■":
        m = max(2, cw // 5)
        draw.rectangle([x + m, cy - (cw - 2 * m) // 2, x1 - m, cy + (cw - 2 * m) // 2], fill=fg)
        return True
    if ch == "─":
        draw.rectangle([x, cy - t // 2, x1, cy + (t - 1) // 2], fill=fg)
        return True
    if ch == "│":
        draw.rectangle([cx - t // 2, y, cx + (t - 1) // 2, y1], fill=fg)
        return True
    if ch in ("╭", "┌"):
        draw.rectangle([cx - t // 2, cy - t // 2, x1, cy + (t - 1) // 2], fill=fg)
        draw.rectangle([cx - t // 2, cy - t // 2, cx + (t - 1) // 2, y1], fill=fg)
        return True
    if ch in ("╮", "┐"):
        draw.rectangle([x, cy - t // 2, cx + (t - 1) // 2, cy + (t - 1) // 2], fill=fg)
        draw.rectangle([cx - t // 2, cy - t // 2, cx + (t - 1) // 2, y1], fill=fg)
        return True
    if ch in ("╰", "└"):
        draw.rectangle([cx - t // 2, cy - t // 2, x1, cy + (t - 1) // 2], fill=fg)
        draw.rectangle([cx - t // 2, y, cx + (t - 1) // 2, cy + (t - 1) // 2], fill=fg)
        return True
    if ch in ("╯", "┘"):
        draw.rectangle([x, cy - t // 2, cx + (t - 1) // 2, cy + (t - 1) // 2], fill=fg)
        draw.rectangle([cx - t // 2, y, cx + (t - 1) // 2, cy + (t - 1) // 2], fill=fg)
        return True
    if ch == "├":
        draw.rectangle([cx - t // 2, y, cx + (t - 1) // 2, y1], fill=fg)
        draw.rectangle([cx - t // 2, cy - t // 2, x1, cy + (t - 1) // 2], fill=fg)
        return True
    if ch == "┤":
        draw.rectangle([cx - t // 2, y, cx + (t - 1) // 2, y1], fill=fg)
        draw.rectangle([x, cy - t // 2, cx + (t - 1) // 2, cy + (t - 1) // 2], fill=fg)
        return True
    return False


class CastRenderer:
    def __init__(
        self,
        cols: int,
        rows: int,
        font_size: int = 24,
        aspect: tuple[int, int] | None = (16, 10),
        margin_top: int = 24,
        margin_bottom: int = 60,
        margin_x: int = 32,
        flat: bool = False,
    ) -> None:
        self.cols = cols
        self.rows = rows
        reg_path = "/usr/share/fonts/TTF/Iosevka-Regular.ttc"
        bold_path = "/usr/share/fonts/TTF/Iosevka-Bold.ttc"
        # index=1 is 'Iosevka Term' Regular/Bold; index=9 is 'Iosevka Term' Italic/Bold Italic
        self.font_reg = ImageFont.truetype(reg_path, font_size, index=1)
        self.font_bold = ImageFont.truetype(bold_path, font_size, index=1)
        self.font_pop = ImageFont.truetype(bold_path, int(round(font_size * 1.45)), index=1)
        self.font_ital = ImageFont.truetype(reg_path, font_size, index=9)
        self.font_bi = ImageFont.truetype(bold_path, font_size, index=9)

        self.cw = max(1, int(round(self.font_reg.getlength("M"))))
        ascent, descent = self.font_reg.getmetrics()
        self.ch = ascent + descent + 4
        self.pad_x = 18
        self.pad_y = 14
        self.pad_bottom = margin_bottom if flat else 14

        self.term_w = self.cols * self.cw + 2 * self.pad_x
        self.term_h = self.rows * self.ch + self.pad_y + self.pad_bottom
        if flat:
            self.img_w = (self.term_w + 1) & ~1
            self.img_h = (self.term_h + 1) & ~1
            self.ox, self.oy = 0, 0
            self.base_img = Image.new("RGB", (self.img_w, self.img_h), GH_LIGHT_BG)
            self._row_cache: dict[int, tuple[tuple, Image.Image]] = {}
            return

        # Ensure even dimensions for H.264 yuv420p; pad horizontally to target aspect ratio
        min_w = self.term_w + 2 * margin_x
        min_h = self.term_h + margin_top + margin_bottom
        if aspect is not None:
            aw, ah = aspect
            target_w = int(round(min_h * aw / ah))
            img_w = max(min_w, target_w)
            img_h = min_h
        else:
            img_w, img_h = min_w, min_h
        self.img_w = (img_w + 1) & ~1
        self.img_h = (img_h + 1) & ~1

        # Pre-render static clean white canvas + minimal soft shadow + crisp 1px border
        base = Image.new("RGBA", (self.img_w, self.img_h), (255, 255, 255, 255))
        shadow = Image.new("RGBA", (self.img_w, self.img_h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        ox = (self.img_w - self.term_w) // 2
        oy = margin_top
        self.ox, self.oy = ox, oy
        sd.rectangle([ox, oy + 4, ox + self.term_w - 1, oy + self.term_h - 1 + 4], fill=(15, 23, 42, 26))
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=9))
        base = Image.alpha_composite(base, shadow)
        bd = ImageDraw.Draw(base)
        bd.rectangle([ox, oy, ox + self.term_w - 1, oy + self.term_h - 1], fill=(255, 255, 255, 255), outline=(208, 215, 222, 255), width=1)
        self.base_img = base.convert("RGB")
        self._row_cache: dict[int, tuple[tuple, Image.Image]] = {}

    def _render_row(self, line: dict) -> Image.Image:
        row_img = Image.new("RGB", (self.cols * self.cw, self.ch), GH_LIGHT_BG)
        draw = ImageDraw.Draw(row_img)
        col = 0
        while col < self.cols:
            cell = line[col]
            ch = cell.data
            fg = resolve_rgb(cell.fg, GH_LIGHT_FG)
            bg = resolve_rgb(cell.bg, GH_LIGHT_BG)
            if cell.reverse:
                fg, bg = bg, fg
            if cell.blink:  # dim
                fg = blend(fg, bg, 0.50)

            # Check if special vector glyph
            if ch and ch != " " and (
                ch in "█▀▄▌▐■─│╭┌╮┐╰└╯┘├┤" or ("▁" <= ch <= "▇") or ("\u2589" <= ch <= "\u258f")
            ):
                px = col * self.cw
                if bg != GH_LIGHT_BG:
                    draw.rectangle([px, 0, px + self.cw - 1, self.ch - 1], fill=bg)
                draw_special_glyph(draw, ch, px, 0, self.cw, self.ch, fg)
                if cell.underscore:
                    draw.rectangle([px, self.ch - 3, px + self.cw - 1, self.ch - 2], fill=fg)
                col += 1
                continue

            # Batch contiguous run with identical style (fg, bg, bold, italics, underscore)
            style = (fg, bg, cell.bold, cell.italics, cell.underscore)
            start = col
            chars = [ch if ch else " "]
            col += 1
            while col < self.cols:
                nc = line[col]
                nch = nc.data
                if nch and nch != " " and (
                    nch in "█▀▄▌▐■─│╭┌╮┐╰└╯┘├┤" or ("▁" <= nch <= "▇") or ("\u2589" <= nch <= "\u258f")
                ):
                    break
                nfg = resolve_rgb(nc.fg, GH_LIGHT_FG)
                nbg = resolve_rgb(nc.bg, GH_LIGHT_BG)
                if nc.reverse:
                    nfg, nbg = nbg, nfg
                if nc.blink:
                    nfg = blend(nfg, nbg, 0.50)
                if (nfg, nbg, nc.bold, nc.italics, nc.underscore) != style:
                    break
                chars.append(nch if nch else " ")
                col += 1

            px = start * self.cw
            run_w = (col - start) * self.cw
            if bg != GH_LIGHT_BG:
                draw.rectangle([px, 0, px + run_w - 1, self.ch - 1], fill=bg)
            text = "".join(chars)
            if text.strip():
                if cell.bold and cell.italics:
                    font = self.font_bi
                elif cell.bold:
                    font = self.font_bold
                elif cell.italics:
                    font = self.font_ital
                else:
                    font = self.font_reg
                draw.text((px, 1), text, font=font, fill=fg)
            if cell.underscore:
                draw.rectangle([px, self.ch - 3, px + run_w - 1, self.ch - 2], fill=fg)
        return row_img

    def render(
        self,
        screen: TrueColorScreen,
        show_cursor: bool = True,
        popover: tuple[str, float] | None = None,
    ) -> Image.Image:
        img = self.base_img.copy()
        x0 = self.ox + self.pad_x
        y0 = self.oy + self.pad_y
        vp_top, vp_bot = y0, y0 + self.rows * self.ch

        for row in range(self.rows):
            line = screen.buffer[row]
            sig = tuple(
                (c.data, c.fg, c.bg, c.bold, c.italics, c.underscore, c.reverse, c.blink)
                for col in range(self.cols)
                for c in (line[col],)
            )
            cached = self._row_cache.get(row)
            if cached is not None and cached[0] == sig:
                row_img = cached[1]
            else:
                row_img = self._render_row(line)
                self._row_cache[row] = (sig, row_img)
            img.paste(row_img, (x0, y0 + row * self.ch))

        draw = ImageDraw.Draw(img)

        # Composite Kitty/Ghostty inline images clipped to terminal viewport
        for pi in screen.images:
            if pi.resized is None:
                tw = max(1, pi.cols * self.cw)
                th = max(1, pi.rows * self.ch)
                iw, ih = pi.img.size
                scale = min(tw / iw, th / ih)
                rw, rh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
                pi.resized = pi.img.resize((rw, rh), Image.Resampling.LANCZOS)
            rw, rh = pi.resized.size
            ix = x0 + pi.col * self.cw
            iy = y0 + pi.row * self.ch
            # Clip vertically to [vp_top, vp_bot]
            c_top = max(0, vp_top - iy)
            c_bot = min(rh, vp_bot - iy)
            if c_bot > c_top:
                cropped = pi.resized.crop((0, c_top, rw, c_bot))
                img.paste(cropped, (ix, iy + c_top), cropped)

        if show_cursor and not screen.cursor.hidden:
            cx = min(max(screen.cursor.x, 0), self.cols - 1)
            cy = min(max(screen.cursor.y, 0), self.rows - 1)
            px = x0 + cx * self.cw
            py = y0 + cy * self.ch
            draw.rectangle([px, py + 2, px + self.cw - 1, py + self.ch - 3], fill=(9, 105, 218))

        # Optional fading bottom-right keycap popover (e.g. "Ctrl+O")
        if popover is not None:
            label, alpha = popover
            if alpha > 0.01:
                overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
                od = ImageDraw.Draw(overlay)
                tw = int(round(self.font_pop.getlength(label)))
                ascent, descent = self.font_pop.getmetrics()
                th = ascent + descent
                px_pad, py_pad = 22, 12
                pw, ph = tw + 2 * px_pad, th + 2 * py_pad
                bx = self.ox + self.term_w - pw - 22
                by = self.oy + self.term_h - ph - 20
                a_bg = int(round(238 * alpha))
                a_bd = int(round(255 * alpha))
                a_fg = int(round(255 * alpha))
                od.rounded_rectangle(
                    [bx, by, bx + pw, by + ph],
                    radius=10,
                    fill=(36, 41, 47, a_bg),
                    outline=(87, 96, 106, a_bd),
                    width=2,
                )
                od.text((bx + px_pad, by + py_pad), label, font=self.font_pop, fill=(255, 255, 255, a_fg))
                img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        return img


def main() -> int:
    ap = argparse.ArgumentParser(description="Render .cast to crisp H.264 .mp4 and/or .png stills.")
    ap.add_argument("cast", help="Input asciinema v2 .cast file")
    ap.add_argument("-o", "--out", required=True, help="Output .mp4 path")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--font-size", type=int, default=22)
    ap.add_argument("--aspect", default="16:10", help="Target aspect ratio W:H (e.g. 16:10, 16:9, or none)")
    ap.add_argument("--margin-bottom", type=int, default=64, help="Bottom canvas margin in px (clears scrubber)")
    ap.add_argument("--flat", action="store_true", help="Edge-to-edge terminal with no outer margin, border, or shadow")
    ap.add_argument("--max-idle", type=float, default=1.5, help="Cap idle pauses (s); 0 disables")
    ap.add_argument("--png-at", type=float, action="append", default=[], help="Save PNG still at video time (s)")
    args = ap.parse_args()

    with open(args.cast, "r", encoding="utf-8") as f:
        header = json.loads(f.readline())
        raw_events = [json.loads(line) for line in f if line.strip()]

    cols = int(header["width"])
    rows = int(header["height"])

    # Compress dead idle gaps while keeping all active streaming/progress 1.0x real-time
    events: list[tuple[float, str, str]] = []
    acc_t = 0.0
    prev_t = 0.0
    for ts, kind, data in raw_events:
        if kind not in ("o", "k"):
            continue
        dt = max(0.0, float(ts) - prev_t)
        prev_t = float(ts)
        if args.max_idle > 0.0 and dt > args.max_idle:
            dt = args.max_idle
        acc_t += dt
        events.append((acc_t, kind, data))

    total_dur = (events[-1][0] if events else 1.0) + 0.8
    total_frames = max(1, int(round(total_dur * args.fps)))

    aspect: tuple[int, int] | None = None
    if args.aspect and args.aspect.lower() != "none" and ":" in args.aspect:
        aw, ah = args.aspect.split(":", 1)
        aspect = (int(aw), int(ah))

    screen = TrueColorScreen(cols, rows)
    stream = pyte.Stream(screen)
    kitty = KittyStreamFilter(screen, stream)
    renderer = CastRenderer(cols, rows, font_size=args.font_size, aspect=aspect, margin_bottom=args.margin_bottom, flat=args.flat)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{renderer.img_w}x{renderer.img_h}",
        "-r", str(args.fps),
        "-i", "-",
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "iec61966-2-1", "-color_range", "tv",
        "-preset", "fast", "-movflags", "+faststart",
        str(out_path),
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert ff.stdin is not None

    png_targets = sorted(args.png_at)
    png_saved: set[int] = set()

    ev_i = 0
    cached_bytes: bytes | None = None
    last_pop_label = ""
    last_pop_t = -99.0
    POP_HOLD = 0.85
    POP_FADE = 0.45
    t_render0 = time.monotonic()
    t_last_log = t_render0

    for frame in range(total_frames):
        t = frame / float(args.fps)
        dirty = (cached_bytes is None)
        while ev_i < len(events) and events[ev_i][0] <= t:
            ev_t, kind, data = events[ev_i]
            if kind == "o":
                kitty.feed(data)
            elif kind == "k":
                last_pop_label = data
                last_pop_t = ev_t
            ev_i += 1
            dirty = True

        # Compute popover fade state
        popover: tuple[str, float] | None = None
        age = t - last_pop_t
        if last_pop_label and 0.0 <= age <= POP_HOLD + POP_FADE:
            alpha = 1.0 if age <= POP_HOLD else max(0.0, 1.0 - (age - POP_HOLD) / POP_FADE)
            popover = (last_pop_label, alpha)
            dirty = True

        if dirty:
            img = renderer.render(screen, popover=popover)
            cached_bytes = img.tobytes()
            for idx, pt in enumerate(png_targets):
                if idx not in png_saved and t >= pt:
                    png_path = out_path.with_name(f"{out_path.stem}_frame{idx}.png")
                    img.save(png_path)
                    png_saved.add(idx)
        ff.stdin.write(cached_bytes)
        now = time.monotonic()
        if now - t_last_log >= 1.0 or frame + 1 == total_frames:
            fps_r = (frame + 1) / max(1e-6, now - t_render0)
            pct = 100.0 * (frame + 1) / total_frames
            print(f"[render] {frame + 1}/{total_frames} ({pct:.0f}%) @ {fps_r:.1f} fps", file=sys.stderr, flush=True)
            t_last_log = now

    ff.stdin.close()
    rc = ff.wait()
    if rc != 0:
        print(f"ffmpeg failed with code {rc}", file=sys.stderr)
        return rc

    print(
        f"Rendered {total_frames} frames ({total_dur:.1f}s @ {args.fps}fps, {renderer.img_w}x{renderer.img_h}) -> {out_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
