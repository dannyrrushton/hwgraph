"""Layer 1: objective, measurable handwriting features.

Every feature here is a geometric measurement that a human can verify with a ruler
and protractor. Nothing in this module makes a psychological claim.

Units: lengths are normalised by x-height (the height of lowercase letters) unless
the name says otherwise, so the features are independent of scan resolution.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .ingest import Line, Page

FEATURE_DOCS: dict[str, str] = {
    "slant_deg": "Median letter slant from vertical; + = leans right",
    "slant_std_deg": "Variability of slant across lines",
    "line_direction_deg": "Overall direction of text lines vs. the image edge; + = rising (meaningful for flat scans, not phone photos)",
    "baseline_waviness": "Std of baseline height within a line / x-height",
    "line_angle_std_deg": "Variability of per-line direction",
    "x_height_px": "Median lowercase letter height in pixels",
    "x_height_mm": "Median lowercase letter height in mm (needs --dpi)",
    "x_height_rel": "x-height / page width",
    "size_variability": "Coefficient of variation of local x-height",
    "word_spacing": "Mean gap between words / x-height",
    "letter_spacing": "Mean gap inside words / x-height",
    "line_spacing": "Distance between consecutive baselines / x-height",
    "stroke_width": "Mean pen stroke width / x-height",
    "stroke_width_px": "Mean pen stroke width in pixels",
    "ink_darkness": "Mean darkness of ink pixels (0-1); weak pressure proxy for offline scans",
    "connectedness": "1 - (pieces per word - 1)/letters estimate; higher = more connected script",
    "pieces_per_word": "Connected ink components per word",
    "loops_per_word": "Enclosed loops (holes) per word",
    "margin_left": "Left margin / page width",
    "margin_right": "Right margin / page width",
    "margin_top": "Top margin / page height",
    "margin_left_drift": "Change in line start position per line / x-height; + = margin widens downward",
    "margin_left_std": "Std of line start position / x-height",
    "ink_density": "Ink pixels / text bounding-box area",
    "n_lines": "Number of detected text lines",
    "n_words": "Estimated number of words",
}


@dataclass
class LineStats:
    slant: float
    x_height: float
    core_top: int     # in line coordinates
    core_bot: int
    angle: float
    waviness: float
    local_xh: list[float]
    word_gaps: list[float]
    letter_gaps: list[float]
    n_words: int
    x_start: int
    x_end: int


def _core_band(strip: np.ndarray) -> tuple[int, int]:
    """Rows containing the bulk of lowercase ink (the 'x-height' band)."""
    prof = strip.sum(axis=1).astype(np.float64)
    if prof.max() == 0:
        return 0, 0
    # Smooth so thin-stroke writing (spiky row profile) still yields a full x-height band.
    k = max(3, (strip.shape[0] // 25) | 1)
    prof = np.convolve(prof, np.ones(k) / k, mode="same")
    peak = int(np.argmax(prof))
    thr = 0.40 * prof[peak]
    top = peak
    while top > 0 and prof[top - 1] >= thr:
        top -= 1
    bot = peak
    while bot < len(prof) - 1 and prof[bot + 1] >= thr:
        bot += 1
    return top, bot + 1


def _shear(strip: np.ndarray, tan_a: float, pad: int) -> np.ndarray:
    h, w = strip.shape
    # x' = x - (h - y) * t + pad : undoes a slant whose tops lean right by angle a
    M = np.float32([[1, tan_a, pad - h * tan_a], [0, 1, 0]])
    return cv2.warpAffine(strip, M, (w + 2 * pad, h), flags=cv2.INTER_NEAREST, borderValue=0)


def estimate_slant(strip: np.ndarray, max_deg: float = 45.0) -> float:
    h, w = strip.shape
    scale = min(1.0, 120 / max(h, 1))
    if scale < 1.0:
        strip = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        h, w = strip.shape
    pad = int(h * math.tan(math.radians(max_deg))) + 2

    min_run = max(3, int(0.12 * h))

    def score(a: float) -> float:
        # Vinciarelli & Luettin: only columns whose ink forms ONE contiguous vertical run
        # count, so horizontal strokes (connectors, underlines, t-bars) don't bias slant.
        s = _shear(strip, math.tan(math.radians(a)), pad) > 0
        cnt = s.sum(axis=0)
        has = cnt > 0
        first = np.argmax(s, axis=0)
        last = s.shape[0] - 1 - np.argmax(s[::-1], axis=0)
        contiguous = has & (cnt == (last - first + 1)) & (cnt >= min_run)
        return float((cnt[contiguous].astype(np.float64) ** 2).sum())

    coarse = np.arange(-max_deg, max_deg + 1e-9, 3.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 3, best + 3 + 1e-9, 0.5)
    return float(max(fine, key=score))


def _gaps(binary_cols: np.ndarray) -> list[int]:
    """Lengths of empty runs strictly inside the ink extent."""
    on = binary_cols > 0
    idx = np.nonzero(on)[0]
    if len(idx) < 2:
        return []
    on = on[idx[0]: idx[-1] + 1]
    gaps, run = [], 0
    for v in on:
        if v:
            if run:
                gaps.append(run)
            run = 0
        else:
            run += 1
    return gaps


def analyze_line(line: Line) -> LineStats | None:
    strip = line.binary
    top, bot = _core_band(strip)
    xh = float(bot - top)
    if xh < 3:
        return None
    slant = estimate_slant(strip)

    # Deslant before measuring horizontal gaps so slanted letters don't hide gaps.
    pad = int(strip.shape[0] * math.tan(math.radians(abs(slant)))) + 2
    upright = _shear(strip, math.tan(math.radians(slant)), pad)
    cols = upright.sum(axis=0)
    gaps = _gaps(cols)
    word_thr = 0.55 * xh
    word_gaps = [g / xh for g in gaps if g >= word_thr]
    letter_gaps = [g / xh for g in gaps if g < word_thr and g >= 1]

    # Local core bands along the line -> baseline angle, waviness, size variability.
    xs = np.nonzero(strip.any(axis=0))[0]
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    chunk = max(int(3 * xh), 8)
    centers, bottoms, local_xh = [], [], []
    for cx in range(x0, x1, chunk):
        sub = strip[:, cx: min(cx + chunk, x1)]
        if sub.sum() / 255 < 0.15 * xh * xh:
            continue
        t, b = _core_band(sub)
        if b - t < 2:
            continue
        centers.append(cx + sub.shape[1] / 2)
        bottoms.append(b)
        local_xh.append(b - t)
    angle, wav = 0.0, 0.0
    if len(centers) >= 3:
        c, bt = np.array(centers), np.array(bottoms, float)
        k, m = np.polyfit(c, bt, 1)
        angle = -math.degrees(math.atan(k))  # image y grows downward
        wav = float(np.std(bt - (k * c + m)) / xh)

    return LineStats(
        slant=slant, x_height=xh, core_top=top, core_bot=bot, angle=angle, waviness=wav,
        local_xh=local_xh, word_gaps=word_gaps, letter_gaps=letter_gaps,
        n_words=len(word_gaps) + 1, x_start=x0, x_end=x1,
    )


def extract_features(page: Page, dpi: float | None = None) -> dict[str, float]:
    H, W = page.binary.shape
    stats: list[tuple[Line, LineStats]] = []
    for ln in page.lines:
        s = analyze_line(ln)
        if s is not None:
            stats.append((ln, s))
    f: dict[str, float] = {k: float("nan") for k in FEATURE_DOCS}
    f["n_lines"] = float(len(stats))
    f["line_direction_deg"] = page.skew_deg
    if not stats:
        return f

    xh = float(np.median([s.x_height for _, s in stats]))
    w8 = np.array([s.x_end - s.x_start for _, s in stats], float)  # weight lines by length
    slants = np.array([s.slant for _, s in stats])
    f["slant_deg"] = float(np.median(np.repeat(slants, np.maximum(1, (w8 / w8.max() * 10).astype(int)))))
    f["slant_std_deg"] = float(np.std(slants)) if len(slants) > 1 else 0.0
    f["baseline_waviness"] = float(np.average([s.waviness for _, s in stats], weights=w8))
    angles = [s.angle for _, s in stats]
    f["line_angle_std_deg"] = float(np.std(angles)) if len(angles) > 1 else 0.0
    f["x_height_px"] = xh
    f["x_height_mm"] = xh / dpi * 25.4 if dpi else float("nan")
    f["x_height_rel"] = xh / W
    lx = np.concatenate([np.array(s.local_xh, float) for _, s in stats if s.local_xh] or [np.array([xh])])
    f["size_variability"] = float(lx.std() / lx.mean()) if lx.mean() > 0 else 0.0

    wg = [g for _, s in stats for g in s.word_gaps]
    lg = [g for _, s in stats for g in s.letter_gaps]
    f["word_spacing"] = float(np.mean(wg)) if wg else float("nan")
    f["letter_spacing"] = float(np.mean(lg)) if lg else 0.0
    n_words = sum(s.n_words for _, s in stats)
    f["n_words"] = float(n_words)

    baselines = [ln.y0 + s.core_bot for ln, s in stats]
    if len(baselines) > 1:
        f["line_spacing"] = float(np.median(np.diff(baselines)) / xh)

    # Stroke width ~ 2 * area / perimeter for thin strokes.
    contours, hier = cv2.findContours(page.binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    area = float((page.binary > 0).sum())
    perim = sum(cv2.arcLength(c, True) for c in contours)
    sw = 2 * area / perim if perim > 0 else float("nan")
    f["stroke_width_px"] = sw
    f["stroke_width"] = sw / xh
    ink = page.gray[page.binary > 0]
    f["ink_darkness"] = float(1 - ink.mean() / 255) if ink.size else float("nan")

    n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(page.binary, 8)
    min_piece = 0.04 * xh * xh
    pieces = int((cc_stats[1:, cv2.CC_STAT_AREA] >= min_piece).sum())
    f["pieces_per_word"] = pieces / max(n_words, 1)
    holes = 0
    if hier is not None:
        min_hole = 0.02 * xh * xh
        for i, c in enumerate(contours):
            if hier[0][i][3] != -1 and cv2.contourArea(c) >= min_hole:
                holes += 1
    f["loops_per_word"] = holes / max(n_words, 1)
    # Rough letters-per-word from line length; used only to scale connectedness to 0..1.
    letters = sum((s.x_end - s.x_start) / (0.75 * xh) for _, s in stats) / max(n_words, 1)
    f["connectedness"] = float(np.clip(1 - (f["pieces_per_word"] - 1) / max(letters - 1, 1), 0, 1))

    bx, by, bw, bh = page.ink_bbox
    f["margin_left"] = bx / W
    f["margin_right"] = (W - (bx + bw)) / W
    f["margin_top"] = by / H
    starts = np.array([s.x_start for _, s in stats], float)
    if len(starts) > 1:
        f["margin_left_drift"] = float(np.polyfit(np.arange(len(starts)), starts, 1)[0] / xh)
        f["margin_left_std"] = float(starts.std() / xh)
    f["ink_density"] = area / max(bw * bh, 1)
    return f
