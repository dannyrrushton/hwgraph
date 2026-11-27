"""QA overlay: draws detected lines, x-height band, baseline and per-line slant."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .features import analyze_line
from .ingest import Page


def debug_overlay(page: Page) -> np.ndarray:
    """Draw detected lines, core (x-height) band, baseline and slant for visual QA."""
    vis = cv2.cvtColor(page.gray, cv2.COLOR_GRAY2BGR)
    for ln in page.lines:
        s = analyze_line(ln)
        cv2.rectangle(vis, (0, ln.y0), (vis.shape[1] - 1, ln.y1), (200, 200, 200), 1)
        if s is None:
            continue
        yb = ln.y0 + s.core_bot
        yt = ln.y0 + s.core_top
        cv2.line(vis, (s.x_start, yb), (s.x_end, yb), (0, 0, 255), 2)
        cv2.line(vis, (s.x_start, yt), (s.x_end, yt), (0, 160, 255), 1)
        # slant indicator at line start
        L = int(2.5 * s.x_height)
        dx = int(L * math.tan(math.radians(s.slant)))
        x0 = max(5, s.x_start - 30)
        cv2.line(vis, (x0, yb), (x0 + dx, yb - L), (0, 180, 0), 2)
        cv2.putText(vis, f"{s.slant:+.0f}", (x0 + dx + 3, yb - L), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 140, 0), 1, cv2.LINE_AA)
    return vis
