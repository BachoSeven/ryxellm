#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.24", "opencv-python-headless>=4.8", "scipy>=1.11"]
# ///
"""Inspect and refine LightOnOCR page boxes without rerunning the model."""

from __future__ import annotations

import argparse
import base64
import binascii
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import sys
from typing import Literal, TypeAlias
from urllib.parse import unquote

import cv2
from cv2.typing import MatLike
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

Image: TypeAlias = MatLike
Method: TypeAlias = Literal["baseline", "edges", "layout"]
MARKER = re.compile(r"^!\[([a-z][a-z0-9_]*\+?)\]\(([^)\r\n]+)\)", re.MULTILINE)
COORDS = re.compile(r"\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*")
VISUAL = {"image", "chart", "header_image", "footer_image"}
READ_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return (self.left + self.right) / 2, (self.top + self.bottom) / 2

    def intersection(self, other: Box) -> int:
        return max(0, min(self.right, other.right) - max(self.left, other.left)) * max(
            0, min(self.bottom, other.bottom) - max(self.top, other.top)
        )

    def iou(self, other: Box) -> float:
        common = self.intersection(other)
        return common / (self.area + other.area - common)

    def displacement(self, other: Box) -> float:
        return (
            ((self.left - other.left) / self.width) ** 2
            + ((self.right - other.right) / self.width) ** 2
            + ((self.top - other.top) / self.height) ** 2
            + ((self.bottom - other.bottom) / self.height) ** 2
        ) / 4

    def union(self, other: Box) -> Box:
        return Box(min(self.left, other.left), min(self.top, other.top),
                   max(self.right, other.right), max(self.bottom, other.bottom))

    def expand(self, x: int, y: int, width: int, height: int) -> Box:
        return Box(max(0, self.left - x), max(0, self.top - y),
                   min(width, self.right + x), min(height, self.bottom + y))

    def normalized(self, width: int, height: int) -> str:
        return ",".join(map(str, (
            self.left * 1000 // width, self.top * 1000 // height,
            math.ceil(self.right * 1000 / width), math.ceil(self.bottom * 1000 / height),
        )))


@dataclass(frozen=True)
class Region:
    label: str
    destination_span: tuple[int, int]
    box: Box


def recover_crop(page: Image, crop: Image) -> Box | None:
    """Locate an exported figure by its pixels, allowing small JPEG decoder differences."""
    height, width = crop.shape[:2]
    if height > page.shape[0] or width > page.shape[1] or float(crop.std(axis=(0, 1)).max()) < 1:
        return None
    scores = cv2.matchTemplate(page, crop, cv2.TM_SQDIFF)
    _, _, (x, y), _ = cv2.minMaxLoc(scores)
    patch = page[y:y + height, x:x + width]
    if float(cv2.absdiff(patch, crop).mean()) > 2.0:
        return None
    # Refuse repeated crops when a distinct placement is nearly as plausible.
    scores[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = np.inf
    second, _, (sx, sy), _ = cv2.minMaxLoc(scores)
    if math.isfinite(second):
        alternate = page[sy:sy + height, sx:sx + width]
        error = float(cv2.absdiff(patch, crop).mean())
        if float(cv2.absdiff(alternate, crop).mean()) <= error + 0.25:
            return None
    return Box(x, y, x + width, y + height)


def read_regions(markdown: str, directory: Path, page: Image) -> list[Region]:
    height, width = page.shape[:2]
    regions: list[Region] = []
    for match in MARKER.finditer(markdown):
        label = match[1].removesuffix("+")
        dest = match[2].strip()
        coords = COORDS.fullmatch(dest)
        box: Box | None = None
        if coords:
            a, b, c, d = map(int, coords.groups())
            if 0 <= a < c <= 1000 and 0 <= b < d <= 1000:
                box = Box(a * width // 1000, b * height // 1000,
                          (c * width + 999) // 1000, (d * height + 999) // 1000)
        elif label in VISUAL:
            crop: Image | None = None
            if dest.startswith("data:image/png;base64,"):
                try:
                    data = base64.b64decode(dest.partition(",")[2], validate=True)
                    if data:
                        crop = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), READ_FLAGS)
                except (binascii.Error, cv2.error):
                    pass
            elif Path(dest).suffix.lower() == ".png":
                path = directory / unquote(dest)
                if path.is_file():
                    crop = cv2.imread(str(path), READ_FLAGS)
            if crop is not None:
                box = recover_crop(page, crop)
        else:
            continue
        if box is None:
            print(f"Skipping {label} at character {match.start()} without a reliable box", file=sys.stderr)
        else:
            regions.append(Region(label, match.span(2), box))
    return regions


def remove_background(page: Image) -> tuple[Image, Image]:
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    small = cv2.resize(gray, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA)
    kernel = max(3, min(51, round(min(small.shape) * 0.10) | 1))
    background = cv2.resize(cv2.medianBlur(small, kernel), (width, height))
    flat = cv2.divide(gray, cv2.max(background, 1), scale=255)
    ink = cv2.bitwise_not(flat)
    threshold, _ = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, binary = cv2.threshold(ink, max(15, threshold * 0.7), 255, cv2.THRESH_BINARY)
    return flat, binary


def components(mask: Image, ink: Image, min_area: int) -> list[Box]:
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: list[Box] = []
    for x, y, w, h, area in stats[1:].tolist():
        if area >= min_area and w >= 2 and h >= 2:
            a, b, width, height = cv2.boundingRect(ink[y:y + h, x:x + w])
            if width and height:
                boxes.append(Box(x + a, y + b, x + a + width, y + b + height))
    return boxes


def find_candidates(binary: Image) -> tuple[list[Box], list[Box]]:
    height, width = binary.shape
    noise_area = max(4, round(width * height / 140_000))
    ink = components(binary, binary, noise_area)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (
        max(3, round(width / 65) | 1), max(1, round(height / 500) | 1),
    ))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return ink, components(closed, binary, noise_area * 3)


def group_around(box: Box, ink: list[Box]) -> Box | None:
    selected = [part for part in ink if box.intersection(part) >= 0.65 * part.area]
    if not selected:
        return None
    return Box(min(part.left for part in selected), min(part.top for part in selected),
               max(part.right for part in selected), max(part.bottom for part in selected))


@dataclass(frozen=True)
class PageTransform:
    sx: float = 1.0
    sy: float = 1.0
    dx: float = 0.0
    dy: float = 0.0

    def apply(self, box: Box, width: int, height: int) -> Box:
        x = self.dx * width + (1 - self.sx) * width / 2
        y = self.dy * height + (1 - self.sy) * height / 2
        left = max(0, round(self.sx * box.left + x))
        top = max(0, round(self.sy * box.top + y))
        right = min(width, round(self.sx * box.right + x))
        bottom = min(height, round(self.sy * box.bottom + y))
        return Box(left, top, right, bottom) if left < right and top < bottom else box


def fit_page_transform(regions: list[Region], visuals: list[Box], groups: list[Box],
                       width: int, height: int, *, translation_only: bool = False) -> PageTransform:
    anchors: list[tuple[float, Box, Box]] = []
    for region in regions:
        source = region.box
        detected = visuals if region.label in VISUAL else groups
        plausible = (box for box in detected if
                     0.50 <= box.width / source.width <= 1.6 and
                     0.50 <= box.height / source.height <= 1.6)
        target = max(plausible, key=source.iou, default=None)
        if target is not None and (iou := source.iou(target)) >= 0.40:
            anchors.append((iou, source, target))
    unique: dict[Box, tuple[float, Box]] = {}
    for iou, source, target in sorted(anchors, key=lambda match: match[0], reverse=True):
        unique.setdefault(target, (iou, source))
    if len(unique) < 3:
        return PageTransform()

    dimensions = np.array([width, height], dtype=float)
    before = np.array([source.center for _, source in unique.values()]) / dimensions - 0.5
    after = np.array([target.center for target in unique]) / dimensions - 0.5
    weights = np.array([iou for iou, _ in unique.values()])[:, None]
    baseline = np.linalg.norm(before - after, axis=1)

    def residual(params: np.ndarray) -> np.ndarray:
        errors = weights * (before * params[:2] + params[2:] - after)
        # Regularize scale on sparse anchors and limit shifts caused by noisy crops.
        return np.concatenate((errors.ravel(), 0.10 * (params[:2] - 1), 0.20 * params[2:]))

    if translation_only:
        def translation_residual(offset: np.ndarray) -> np.ndarray:
            return np.concatenate(((weights * (before + offset - after)).ravel(), 0.20 * offset))

        offset = least_squares(translation_residual, [0.0, 0.0], loss="soft_l1",
                               f_scale=0.015, bounds=(-0.12, 0.12)).x
        fit = np.concatenate(([1.0, 1.0], offset))
    else:
        fit = least_squares(
            residual, [1.0, 1.0, 0.0, 0.0], loss="soft_l1", f_scale=0.015,
            bounds=([0.82, 0.82, -0.12, -0.12], [1.18, 1.18, 0.12, 0.12]),
        ).x
    remaining = np.linalg.norm(before * fit[:2] + fit[2:] - after, axis=1)
    if np.median(baseline - remaining) < 0.002:
        return PageTransform()
    return PageTransform(*fit.tolist())


def align(regions: list[Region], ink: list[Box], groups: list[Box], width: int, height: int) -> list[Box]:
    # A visual block may be a single connected drawing. Line/block candidates
    # help text, but can pull a diagram box onto neighboring prose.
    visual_candidates = [part for part in ink if part.width >= 10 and part.height >= 12]
    transform = fit_page_transform(regions, visual_candidates, groups, width, height)
    priors = [transform.apply(region.box, width, height) for region in regions]
    detected = set(visual_candidates + groups)
    candidates = list(dict.fromkeys(visual_candidates + groups + [
        union for region, prior in zip(regions, priors, strict=True) if region.label not in VISUAL
        if (union := group_around(prior, ink)) is not None
    ]))
    visuals = set(visual_candidates)
    reuse: dict[int, list[int]] = {}
    costs = np.full((len(regions), len(candidates)), np.inf)
    for row, (region, prior) in enumerate(zip(regions, priors, strict=True)):
        visual = region.label in VISUAL
        for col, candidate in enumerate(candidates):
            if visual and candidate not in visuals:
                continue
            if not 0.10 <= candidate.area / prior.area <= 2.2:
                continue
            iou = prior.iou(candidate)
            if iou < (0.08 if visual else 0.24):
                continue
            if visual and (candidate.width < 0.2 * prior.width
                           or candidate.height < 0.30 * prior.height):
                continue
            grouping_penalty = 0.08 if candidate not in detected else 0.0
            costs[row, col] = 1.0 - iou + 0.18 * prior.displacement(candidate) + grouping_penalty
            if prior.intersection(candidate) >= 0.85 * candidate.area:
                reuse.setdefault(col, []).append(row)

    # Normal proposals have one slot. A contained proposal can serve every
    # overlapping region that nearly contains it. A private dummy keeps the page prediction.
    shared = [(col, row) for col, rows in reuse.items() if len(rows) > 1 for row in rows]
    matrix = np.full((len(regions), len(candidates) + len(shared) + len(regions)), np.inf)
    matrix[:, :len(candidates)] = costs
    for extra, (col, row) in enumerate(shared, start=len(candidates)):
        matrix[row, extra] = costs[row, col]
    for row, region in enumerate(regions):
        matrix[row, len(candidates) + len(shared) + row] = 1.03 if region.label in VISUAL else 0.77
    rows, cols = linear_sum_assignment(matrix)
    result = priors.copy()
    for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
        if col < len(candidates):
            result[row] = candidates[col]
        elif col < len(candidates) + len(shared):
            result[row] = candidates[shared[col - len(candidates)][0]]
        original, target = priors[row], result[row]
        if regions[row].label not in VISUAL or original == target:
            continue
        coverage = original.intersection(target) / target.area
        if coverage >= 0.98:
            result[row] = original
            continue
        # Diagram labels are often detached from the largest ink component.
        padding = max(3, round(min(target.width, target.height) * 0.10))
        padded = Box(max(0, target.left - padding), max(0, target.top - padding),
                     min(width, target.right + padding), min(height, target.bottom + padding))
        result[row] = original.union(padded) if coverage >= 0.72 else padded
    return result


@dataclass(frozen=True)
class Proposal:
    box: Box
    cost: float


def extend_text_lines(box: Box, window: Box, ink: list[Box], gap: int) -> tuple[Box, int]:
    pieces = [
        part for part in ink
        if window.intersection(part) >= 0.90 * part.area
        and part.width <= 0.30 * box.width and part.height <= box.height
        and min(box.bottom, part.bottom) - max(box.top, part.top) >= 0.60 * part.height
    ]
    covered = [part for part in pieces if box.intersection(part) >= 0.90 * part.area]
    result, count = box, 0
    for side in (-1, 1):
        near = covered.copy()
        added: list[Box] = []
        candidates = (part for part in pieces if
                      (part.left < box.left if side < 0 else part.right > box.right)
                      and box.intersection(part) < 0.90 * part.area)
        for part in sorted(candidates, key=lambda item: -item.right if side < 0 else item.left):
            for other in near:
                separation = other.left - part.right if side < 0 else part.left - other.right
                y_overlap = min(part.bottom, other.bottom) - max(part.top, other.top)
                if (-min(part.width, other.width) < separation <= gap
                        and y_overlap >= 0.40 * min(part.height, other.height)):
                    added.append(part)
                    near.append(part)
                    break
        if len(added) >= 2:
            for part in added:
                result = result.union(part)
            count += len(added)
    return result, count


def complete_text_edges(box: Box, ink: list[Box], gap: int) -> Box:
    left, right = box.left, box.right
    for part in ink:
        if not 0.15 * part.area <= box.intersection(part) < 0.90 * part.area:
            continue
        y_overlap = min(box.bottom, part.bottom) - max(box.top, part.top)
        if (y_overlap < 0.80 * part.height or part.height > box.height
                or part.width > 0.30 * box.width):
            continue
        if 0 < box.left - part.left <= gap:
            left = min(left, part.left)
        if 0 < part.right - box.right <= gap:
            right = max(right, part.right)
    return Box(left, box.top, right, box.bottom)


def text_proposals(prior: Box, ink: list[Box], groups: list[Box],
                   width: int, height: int, *, extend_lines: bool) -> list[Proposal]:
    window = prior.expand(round(min(0.05 * width, 0.23 * prior.width + 4)),
                          round(min(0.045 * height, 0.50 * prior.height + 4)), width, height)
    inside = group_around(prior, ink)
    expanded = group_around(window, ink)
    grouped = set(groups)
    options = dict.fromkeys([*groups, inside, expanded])
    gap = max(6, round(0.012 * width))
    line_bonus: dict[Box, float] = {}
    if extend_lines and inside is not None:
        line_box, support = extend_text_lines(inside, window, ink, gap)
        if support:
            options[line_box] = None
            line_bonus[line_box] = min(0.12, 0.022 * support)
    # Preserve ink far enough inside the original box to belong to this region.
    trusted = [box for box in ink if prior.intersection(box) >= 0.90 * box.area]
    trusted_area = sum(box.area for box in trusted)
    nearby = [part for part in ink if window.intersection(part) >= 0.90 * part.area] if extend_lines else []
    choices = [Proposal(prior, 0.54)]
    for candidate in options:
        if candidate is None or candidate == prior or window.intersection(candidate) < 0.75 * candidate.area:
            continue
        box = complete_text_edges(candidate, nearby, gap) if nearby else candidate
        overlap = prior.iou(box)
        if overlap < 0.07 or not 0.25 <= box.area / prior.area <= 2.4:
            continue
        kept = sum(box.intersection(part) for part in trusted) / trusted_area if trusted_area else 1.0
        source_cost = 0.04 if candidate not in grouped else 0.0
        cost = (0.52 * (1 - overlap) + 0.16 * prior.displacement(box)
                + 0.24 * (1 - kept) + source_cost - line_bonus.get(candidate, 0.0))
        choices.append(Proposal(box, cost))
    return [choices[0], *sorted(choices[1:], key=lambda choice: choice.cost)[:12]]


def figure_proposals(prior: Box, visuals: list[Box], width: int, height: int) -> list[Proposal]:
    # An already enclosed drawing can have dimension notes outside its main component.
    choices = [Proposal(prior, 0.78)]
    for part in visuals:
        overlap = prior.iou(part)
        if overlap < 0.08 or part.width < 0.20 * prior.width or part.height < 0.30 * prior.height:
            continue
        coverage = prior.intersection(part) / part.area
        if coverage >= 0.98 and overlap >= 0.18:
            choices[0] = Proposal(prior, 0.25)
            continue
        padding = max(3, round(min(part.width, part.height) * 0.10))
        box = part.expand(padding, padding, width, height)
        cost = 0.64 * (1 - overlap) + 0.12 * prior.displacement(box)
        choices.append(Proposal(box, cost))
        if 0.75 <= coverage < 0.98:
            extended = prior.union(box)
            choices.append(Proposal(extended, cost - 0.06))
    return [choices[0], *sorted(choices[1:], key=lambda choice: choice.cost)[:12]]


def nearby_formula_rows(prior: Box, ink: list[Box], figures: list[tuple[Box, Box]],
                        width: int, height: int) -> list[Proposal]:
    # Look for separate ink rows next to a figure. A corrected figure edge
    # can also reveal equations the original crop had swallowed.
    left = prior.left
    adjacent = False
    for original, aligned in figures:
        y_overlap = min(prior.bottom, original.bottom) - max(prior.top, original.top)
        if y_overlap > 0 and 0 <= prior.left - original.right <= 0.09 * width:
            adjacent = True
            left = min(left, max(aligned.right + round(0.012 * width),
                                 prior.left - round(0.30 * width)))
    if not adjacent:
        return []

    reach = round(0.085 * height)
    margin = round(0.022 * height)
    window = Box(left, max(0, prior.top - reach - margin), prior.right,
                 min(height, prior.bottom + reach + margin))
    parts = sorted((part for part in ink if window.intersection(part) >= 0.85 * part.area),
                   key=lambda part: part.top)
    rows: list[Box] = []
    gap = max(2, round(0.006 * height))
    for part in parts:
        if rows and part.top <= rows[-1].bottom + gap:
            rows[-1] = rows[-1].union(part)
        else:
            rows.append(part)
    return [
        Proposal(row, 0.12 + 0.15 * ((row.top - prior.top) / max(1, prior.height)) ** 2
                 + 0.12 * prior.displacement(row))
        for row in rows
        if row.width >= 0.30 * prior.width and row.height <= max(1.4 * prior.height, 0.045 * height)
        and abs(row.top - prior.top) <= reach
        and row.top > window.top + 1 and row.bottom < window.bottom - 1
    ]


def neighbor_edges(boxes: list[Box], width: int, height: int) -> set[tuple[int, int, int]]:
    """Select the nearest box in each direction, given perpendicular overlap."""
    edges: set[tuple[int, int, int]] = set()
    for i, box in enumerate(boxes):
        cx, cy = box.center
        nearest: dict[int, tuple[float, int, int, int]] = {}
        for j, other in enumerate(boxes):
            if i == j:
                continue
            ox, oy = other.center
            x_overlap = min(box.right, other.right) - max(box.left, other.left)
            y_overlap = min(box.bottom, other.bottom) - max(box.top, other.top)
            for axis, delta, overlap, span, dim, across, across_dim in (
                (0, ox - cx, y_overlap, min(box.height, other.height), width, oy - cy, height),
                (1, oy - cy, x_overlap, min(box.width, other.width), height, ox - cx, width),
            ):
                if abs(delta) < 0.01 * dim or overlap < 0.30 * span:
                    continue
                a, b = (i, j) if delta > 0 else (j, i)
                side = axis * 2 + int(delta > 0)
                cost = abs(delta) / dim + 0.20 * abs(across) / across_dim
                match = (cost, a, b, axis)
                if side not in nearest or match < nearest[side]:
                    nearest[side] = match
        edges.update((a, b, axis) for _, a, b, axis in nearest.values())
    return edges


def edge_relation(a: Box, b: Box, axis: int) -> tuple[int, int, int]:
    if axis == 0:
        return b.left - a.right, b.top - a.top, b.bottom - a.bottom
    return b.top - a.bottom, b.left - a.left, b.right - a.right


def align_flexible(regions: list[Region], ink: list[Box], groups: list[Box],
                   width: int, height: int, *, layout_weight: float) -> list[Box]:
    visuals = [box for box in ink if box.width >= 10 and box.height >= 12]
    transform = fit_page_transform(regions, visuals, groups, width, height, translation_only=True)
    priors = [transform.apply(region.box, width, height) for region in regions]
    options = [
        figure_proposals(prior, visuals, width, height) if region.label in VISUAL
        else text_proposals(prior, ink, groups, width, height,
                            extend_lines=region.label in {"text", "title", "header", "footer"})
        for region, prior in zip(regions, priors, strict=True)
    ]
    links: list[list[tuple[int, int, int, tuple[int, int, int]]]] = [[] for _ in regions]
    selected = priors.copy()
    if layout_weight:
        figures = [(prior, min(choices, key=lambda proposal: proposal.cost).box)
                   for region, prior, choices in zip(regions, priors, options, strict=True)
                   if region.label in VISUAL]
        for i, (region, prior, choices) in enumerate(zip(regions, priors, options, strict=True)):
            if region.label == "formula":
                rows = nearby_formula_rows(prior, ink, figures, width, height)
                choices.extend(rows)
                # Seed neighboring rows together so old boxes do not occupy
                # the correction space for each other in the first sweep.
                selected[i] = min(choices, key=lambda proposal: proposal.cost).box if rows else prior
        for a, b, axis in sorted(neighbor_edges(priors, width, height)):
            link = (a, b, axis, edge_relation(priors[a], priors[b], axis))
            links[a].append(link)
            links[b].append(link)
    def score(i: int, proposal: Proposal) -> float:
        candidate = proposal.box
        prior = priors[i]
        penalty = proposal.cost
        for j, other in enumerate(selected):
            if i == j:
                continue
            allowed = prior.intersection(priors[j])
            extra = max(0, candidate.intersection(other) - allowed)
            penalty += 0.62 * extra / min(prior.area, priors[j].area)
        for a, b, axis, predicted in links[i]:
            relation = edge_relation(candidate if i == a else selected[a],
                                     candidate if i == b else selected[b], axis)
            normal, tangent = (width, height) if axis == 0 else (height, width)
            errors = [((new - old) / (0.07 * dimension)) ** 2
                      for new, old, dimension in zip(relation, predicted,
                                                     (normal, tangent, tangent), strict=True)]
            penalty += layout_weight / 3 * sum(error / (1 + error) for error in errors)
        return penalty

    # Each update chooses the lowest total-cost proposal with the other boxes fixed.
    for _ in range(5):
        changed = False
        for indices in (range(len(priors)), reversed(range(len(priors)))):
            for i in indices:
                best = min(options[i], key=lambda proposal: score(i, proposal)).box
                changed |= best != selected[i]
                selected[i] = best
        if not changed:
            break
    return selected


def overlay(page: Image, boxes: list[Box], labels: list[str]) -> Image:
    result = page.copy()
    thickness = max(1, round(max(page.shape[:2]) / 580))
    font_scale = max(0.40, max(page.shape[:2]) / 1500)
    palette = {
        "title": (14, 118, 216), "header": (108, 112, 119), "footer": (108, 112, 119),
        "formula": (135, 147, 21), "table": (135, 147, 21),
    }
    badges: list[Box] = []
    for box, label in zip(boxes, labels, strict=True):
        color = (236, 61, 123) if label in VISUAL else palette.get(label, (234, 99, 42))
        cv2.rectangle(result, (box.left, box.top), (box.right - 1, box.bottom - 1), color, thickness)
        if not label:
            continue
        (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        left = box.left
        top = max(0, box.top - h - baseline - 4)
        w, h = w + 6, h + baseline + 4
        badge = Box(left, top, left + w, top + h)
        for previous in badges:
            if badge.intersection(previous):
                left = previous.right + 2
                badge = Box(left, top, left + w, top + h)
        if badge.right <= page.shape[1] and badge.bottom <= page.shape[0]:
            badges.append(badge)
            cv2.rectangle(result, (left, top), (badge.right - 1, badge.bottom - 1), color, -1)
            cv2.putText(result, label, (left + 3, badge.bottom - baseline - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return result


def png_bytes(image: Image) -> bytes:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode stage PNG")
    return data.tobytes()


def show_kitty(image: Image) -> None:
    terminal = os.get_terminal_size(sys.stderr.fileno())
    height, width = image.shape[:2]
    scale = min(1.0, max(1, terminal.columns - 1) * 8 / width,
                max(1, terminal.lines - 2) * 16 / height)
    width, height = max(1, int(width * scale)), max(1, int(height * scale))
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cols, rows = math.ceil(width / 8), math.ceil(height / 16)
    payload = base64.b64encode(png_bytes(small))
    out = sys.stderr.buffer
    out.write(b"\n" * rows + f"\r\x1b7\x1b[{rows}A".encode())
    for offset in range(0, len(payload), 4096):
        prefix = f"a=T,f=100,q=2,C=1,c={cols},r={rows}," if offset == 0 else ""
        more = int(offset + 4096 < len(payload))
        out.write(f"\x1b_G{prefix}m={more};".encode() + payload[offset:offset + 4096] + b"\x1b\\")
    out.write(b"\x1b8")
    out.flush()


def preview_enabled(mode: str) -> bool:
    if mode == "none" or not sys.stderr.isatty():
        return False
    term = os.environ.get("TERM", "").lower()
    program = os.environ.get("TERM_PROGRAM", "").lower()
    return mode == "kitty" or (
        not os.environ.get("TMUX")
        and (program == "ghostty" or "ghostty" in term or "kitty" in term
             or "GHOSTTY_RESOURCES_DIR" in os.environ or "KITTY_WINDOW_ID" in os.environ)
    )


def write_aligned(directory: Path, markdown_path: Path, markdown: str, page: Image,
                  regions: list[Region], boxes: list[Box]) -> None:
    height, width = page.shape[:2]
    parts: list[str] = []
    offset = 0
    for index, (region, box) in enumerate(zip(regions, boxes, strict=True), 1):
        start, end = region.destination_span
        parts.append(markdown[offset:start])
        if region.label in VISUAL:
            name = f"aligned-figure-{index:03d}.png"
            (directory / name).write_bytes(png_bytes(page[box.top:box.bottom, box.left:box.right]))
            parts.append(name)
        else:
            parts.append(markdown[start:end] if box == region.box else box.normalized(width, height))
        offset = end
    parts.append(markdown[offset:])
    aligned = "".join(parts)
    # Unresolved original links still point back to their original PNGs.
    def rebase(match: re.Match[str]) -> str:
        dest = match[2].strip()
        if Path(dest).suffix.lower() != ".png" or (directory / dest).is_file():
            return match[0]
        source = markdown_path.parent / unquote(dest)
        if not source.is_file():
            return match[0]
        target = os.path.relpath(source.resolve(), directory.resolve())
        return f"![{match[1]}]({target})"

    (directory / "aligned.md").write_text(MARKER.sub(rebase, aligned), encoding="utf-8")


class Arguments(argparse.Namespace):
    image: Path
    markdown: Path
    output_dir: Path | None
    preview: str
    overlay_only: bool
    steps: bool
    method: Method


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="original page image")
    parser.add_argument("markdown", type=Path, help="grounded or exported OCR Markdown")
    parser.add_argument("--output-dir", type=Path, help="new directory for the preview PNG and aligned Markdown")
    parser.add_argument("--preview", choices=("auto", "kitty", "none"), default="auto")
    parser.add_argument("--overlay-only", action="store_true", help="show the original boxes without refinement")
    parser.add_argument("--steps", action="store_true", help="include intermediate preview images")
    parser.add_argument("--method", choices=("baseline", "edges", "layout"), default="baseline",
                        help="alignment objective (default: baseline)")
    args = Arguments()
    parser.parse_args(namespace=args)
    preview = preview_enabled(args.preview)
    if not preview and args.output_dir is None:
        parser.error("use a Ghostty/Kitty terminal or pass --output-dir to save the images")
    page = cv2.imread(str(args.image), READ_FLAGS)
    if page is None:
        parser.error(f"cannot read image {args.image}")
    try:
        markdown = args.markdown.read_text(encoding="utf-8")
        regions = read_regions(markdown, args.markdown.parent, page)
        if not regions:
            parser.error("no grounded or recoverable boxes in Markdown")
        labels = [region.label for region in regions]
        boxes = [region.box for region in regions]
        original = overlay(page, boxes, labels)
        stages = [("01-model-boxes", original)] if args.overlay_only or args.steps else []
        if not args.overlay_only:
            flat, binary = remove_background(page)
            ink, groups = find_candidates(binary)
            height, width = page.shape[:2]
            if args.method == "baseline":
                boxes = align(regions, ink, groups, width, height)
            else:
                boxes = align_flexible(regions, ink, groups, width, height,
                                       layout_weight=0.018 if args.method == "layout" else 0.0)
            aligned = overlay(page, boxes, labels)
            composite = cv2.hconcat([original, aligned])
            if args.steps:
                stages.extend([
                    ("02-background-removed", flat),
                    ("03-binary-ink", cv2.bitwise_not(binary)),
                    ("04-candidates", overlay(page, ink + groups, [""] * (len(ink) + len(groups)))),
                ])
            stages.append(("05-model-and-aligned", composite))
            changed = sum(region.box != box for region, box in zip(regions, boxes, strict=True))
            print(f"{changed}/{len(regions)} boxes adjusted. Final preview shows model (left) and aligned (right).",
                  file=sys.stderr)
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            if not args.overlay_only:
                write_aligned(args.output_dir, args.markdown, markdown, page, regions, boxes)
        for name, image in stages:
            if args.output_dir is not None:
                (args.output_dir / f"{name}.png").write_bytes(png_bytes(image))
            if preview:
                print(name, file=sys.stderr, flush=True)
                show_kitty(image)
    except (OSError, ValueError, cv2.error) as err:
        parser.exit(1, f"error: {err}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
