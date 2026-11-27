"""Image ingestion: load, normalize, deskew, binarize, segment into lines.

Conventions
-----------
* Binary images are uint8 with ink = 255, background = 0.
* Angles are in degrees. Positive skew = text lines rise to the right.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:
    from skimage.filters import threshold_sauvola
except ImportError:  # pragma: no cover
    threshold_sauvola = None


@dataclass
class Line:
    y0: int
    y1: int
    binary: np.ndarray  # cropped line strip (ink=255)


@dataclass
class Page:
    gray: np.ndarray          # deskewed grayscale, original intensities
    binary: np.ndarray        # deskewed binary (ink=255)
    skew_deg: float           # rotation detected/removed (positive = lines rise to the right)
    lines: list[Line] = field(default_factory=list)
    ink_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h on deskewed page


def load_gray(path: str | Path, max_side: int = 2400) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = max_side / max(h, w)
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return gray


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven lighting (phone photos) by dividing out a blurred background."""
    k = max(31, (min(gray.shape) // 20) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.medianBlur(bg, 21)
    norm = cv2.divide(gray, bg, scale=255)
    return norm


def binarize(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    if threshold_sauvola is not None:
        win = max(25, (min(gray.shape) // 40) | 1)
        t = threshold_sauvola(blur, window_size=win, k=0.2)
        ink = (blur < t)
        # Sauvola fires on paper texture; AND with a global Otsu mask to suppress noise.
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        binary = (ink & (otsu > 0)).astype(np.uint8) * 255
    else:
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return remove_artifacts(binary)


def remove_artifacts(binary: np.ndarray) -> np.ndarray:
    """Drop specks and scanner artifacts: page edges, shadows and ruled lines that touch
    the image border or span most of the page."""
    H, W = binary.shape
    # Scan edges are often a dark band along a border; blank a thin frame first.
    f = max(2, int(0.004 * min(H, W)))
    binary = binary.copy()
    binary[:f, :] = 0; binary[-f:, :] = 0; binary[:, :f] = 0; binary[:, -f:] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    x, y, w, h, area = (stats[:, i] for i in range(5))
    min_area = max(4, int(binary.size * 2e-6))
    near = max(f + 2, int(0.02 * min(H, W)))
    touches = (x <= near) | (y <= near) | (x + w >= W - near) | (y + h >= H - near)
    long_thin = ((w > 0.5 * W) & (h < 0.02 * H)) | ((h > 0.5 * H) & (w < 0.02 * W))
    edge_band = touches & ((h > 0.25 * H) | (w > 0.6 * W))
    sparse_big = (w * h > 0.05 * H * W) & (area < 0.02 * w * h)  # thin frame-like outlines
    bx = int(0.03 * W)
    in_side_strip = (x + w <= bx) | (x >= W - bx)  # fragments of a side shadow band
    keep = (area >= min_area) & ~long_thin & ~edge_band & ~sparse_big & ~in_side_strip
    keep[0] = False
    return (keep[labels] * 255).astype(np.uint8)


def _rotate(img: np.ndarray, angle_deg: float, border: int = 0) -> np.ndarray:
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def estimate_skew(binary: np.ndarray, max_angle: float = 15.0) -> float:
    """Angle (deg) at which horizontal projection is sharpest. Positive = lines rise right."""
    small = binary
    scale = 800 / max(binary.shape)
    if scale < 1:
        small = cv2.resize(binary, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def score(a: float) -> float:
        # cv2 positive angle rotates counter-clockwise; to flatten lines rising right
        # we rotate clockwise, i.e. by -a.
        prof = _rotate(small, -a).sum(axis=1).astype(np.float64)
        return float((np.diff(prof) ** 2).sum())

    coarse = np.arange(-max_angle, max_angle + 1e-9, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1.0, best + 1.0 + 1e-9, 0.1)
    return float(max(fine, key=score))


def segment_lines(binary: np.ndarray, min_height: int = 6) -> list[Line]:
    prof = binary.sum(axis=1).astype(np.float64) / 255.0
    if prof.max() == 0:
        return []
    k = max(3, int(len(prof) / 200) | 1)
    smooth = np.convolve(prof, np.ones(k) / k, mode="same")
    thresh = 0.08 * smooth.max()
    on = smooth > thresh
    lines: list[Line] = []
    y = 0
    n = len(on)
    while y < n:
        if on[y]:
            y0 = y
            while y < n and on[y]:
                y += 1
            y1 = y
            if y1 - y0 >= min_height:
                lines.append((y0, y1))
        y += 1
    if not lines:
        return []
    # Expand each band halfway into neighbouring gaps to capture ascenders/descenders.
    out: list[Line] = []
    for i, (y0, y1) in enumerate(lines):
        top = 0 if i == 0 else (lines[i - 1][1] + y0) // 2
        bot = binary.shape[0] if i == len(lines) - 1 else (y1 + lines[i + 1][0]) // 2
        strip = binary[top:bot]
        if strip.any():
            out.append(Line(top, bot, strip))
    # Drop bands that are tiny relative to the median (stray marks, underlines).
    if len(out) > 2:
        med_ink = np.median([l.binary.sum() for l in out])
        out = [l for l in out if l.binary.sum() > 0.15 * med_ink]
    return out


def ingest(path_or_gray, deskew: bool = True) -> Page:
    gray = load_gray(path_or_gray) if not isinstance(path_or_gray, np.ndarray) else path_or_gray
    gray = normalize_illumination(gray)
    binary = binarize(gray)
    skew = estimate_skew(binary) if deskew else 0.0
    if abs(skew) > 0.05:
        binary = _rotate(binary, -skew)
        binary = (binary > 127).astype(np.uint8) * 255
        gray = _rotate(gray, -skew, border=255)
    ys, xs = np.nonzero(binary)
    bbox = (int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1) if len(xs) else (0, 0, 0, 0)
    page = Page(gray=gray, binary=binary, skew_deg=skew, ink_bbox=bbox)
    page.lines = segment_lines(binary)
    return page
