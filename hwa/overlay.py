"""Overlays drawn on the analyzed page.

debug_overlay        plain QA view (analyze.py --overlay): line boxes, baseline, x-height, slant.
measurement_overlay  annotated view for the demo: every measurement drawn where it was taken,
                     with a legend of the page's values and per-line labels in a side gutter.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .features import _core_band, _shear, analyze_line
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


# ------------------------------------------------------------------ annotated measurement overlay
# Three categorical hues (validated all-pairs, incl. colour-blind) for the three line-level
# measurements; everything else is neutral ink. Every mark also carries a text label, because
# orange and aqua sit below 3:1 against the paper.
_PAPER = (251, 252, 254)
_INK = (30, 43, 74)          # text and faded handwriting
_SUB = (81, 96, 127)         # secondary text
_NEUTRAL = (61, 74, 102)     # line spacing, writing area
_BLUE = (37, 125, 224)       # letter-size band and baseline
_ORANGE = (244, 114, 48)     # slant
_AQUA = (0, 184, 148)        # word gaps


def _baseline_points(strip, xh, x0, x1):
    """Local baseline samples along a line (same chunking as features.analyze_line)."""
    chunk = max(int(3 * xh), 8)
    pts = []
    for cx in range(x0, x1, chunk):
        sub = strip[:, cx: min(cx + chunk, x1)]
        if sub.sum() / 255 < 0.15 * xh * xh:
            continue
        t, b = _core_band(sub)
        if b - t >= 2:
            pts.append((cx + sub.shape[1] / 2, b))
    return pts


def _word_gap_spans(strip, slant, xh, y_ref):
    """Word gaps found on the deslanted line (as in analyze_line), mapped back to x positions on
    the original line at height y_ref."""
    h = strip.shape[0]
    t = math.tan(math.radians(slant))
    pad = int(h * abs(t)) + 2
    on = _shear(strip, t, pad).sum(axis=0) > 0
    idx = np.nonzero(on)[0]
    if len(idx) < 2:
        return []
    spans, start = [], None
    for x in range(idx[0], idx[-1] + 1):
        if not on[x] and start is None:
            start = x
        elif on[x] and start is not None:
            if x - start >= 0.55 * xh:
                spans.append((start, x))
            start = None
    back = (h - y_ref) * t - pad              # inverse of the shear at row y_ref
    return [(a + back, b + back) for a, b in spans]


def _dashed(draw, p, q, fill, width, dash=10, gap=8):
    (x0, y0), (x1, y1) = p, q
    n = math.hypot(x1 - x0, y1 - y0)
    if n == 0:
        return
    ux, uy = (x1 - x0) / n, (y1 - y0) / n
    d = 0.0
    while d < n:
        e = min(d + dash, n)
        draw.line([(x0 + ux * d, y0 + uy * d), (x0 + ux * e, y0 + uy * e)], fill=fill, width=width)
        d = e + gap


def _arrow(draw, x, ya, yb, fill, width, head):
    draw.line([(x, ya + head), (x, yb - head)], fill=fill, width=width)
    draw.polygon([(x, ya), (x - head * 0.6, ya + head), (x + head * 0.6, ya + head)], fill=fill)
    draw.polygon([(x, yb), (x - head * 0.6, yb - head), (x + head * 0.6, yb - head)], fill=fill)


def _num(m, k):
    v = m.get(k)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def measurement_overlay(page: Page, metrics: dict | None = None) -> np.ndarray:
    """The page with every measurement drawn where it was taken. Returns a BGR image.

    Faded handwriting; per line: x-height band, fitted baseline with its sample points, slant
    guides against upright, word-gap brackets; line-spacing arrows and line labels in a right-hand
    gutter; writing-area outline with shaded margins; a legend of the page's values on top.
    metrics: page-level values by name (as in the analysis JSON); computed if not given.
    """
    from PIL import Image, ImageDraw, ImageFont

    if metrics is None:
        from .features import extract_features
        metrics = extract_features(page)
    H, W = page.gray.shape
    stats = [(ln, s) for ln in page.lines if (s := analyze_line(ln)) is not None]
    xh = float(np.median([s.x_height for _, s in stats])) if stats else 20.0

    u = max(W, 900) / 1800                          # size unit: marks and text scale with the page
    lw = max(2, round(3 * u))
    fs, fs_title = round(27 * u), round(42 * u)
    font, font_t = ImageFont.load_default(size=fs), ImageFont.load_default(size=fs_title)
    G = round(0.2 * W)                              # right-hand gutter for labels and arrows
    pad = round(28 * u)
    row_h = round(2.7 * fs)
    LEG = pad + round(1.5 * fs_title) + 2 * row_h + pad // 2

    # faded page: paper stays light, ink becomes soft navy so the annotations stand out
    a = (np.clip((255 - page.gray.astype(np.float32)) / 255, 0, 1) ** 0.8 * 0.75)[..., None]
    faded = (np.array(_PAPER) * (1 - a) + np.array(_INK) * a).astype(np.uint8)
    canvas = Image.new("RGB", (W + G, H + LEG), _PAPER)
    canvas.paste(Image.fromarray(faded), (0, LEG))
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    oy = LEG

    # writing area and margins
    bx, by, bw, bh = page.ink_bbox
    if bw and bh:
        shade = (*_NEUTRAL, 22)
        d.rectangle([0, oy, W, oy + by], fill=shade)
        d.rectangle([0, oy + by + bh, W, oy + H], fill=shade)
        d.rectangle([0, oy + by, bx, oy + by + bh], fill=shade)
        d.rectangle([bx + bw, oy + by, W, oy + by + bh], fill=shade)
        for p, q in [((bx, by), (bx + bw, by)), ((bx + bw, by), (bx + bw, by + bh)),
                     ((bx + bw, by + bh), (bx, by + bh)), ((bx, by + bh), (bx, by))]:
            _dashed(d, (p[0], p[1] + oy), (q[0], q[1] + oy), (*_NEUTRAL, 150), max(1, lw - 1))

    baselines = []
    for i, (ln, s) in enumerate(stats, 1):
        y0 = oy + ln.y0
        yt, yb = y0 + s.core_top, y0 + s.core_bot
        # letter-size band (x-height)
        d.rectangle([s.x_start, yt, s.x_end, yb], fill=(*_BLUE, 34))
        _dashed(d, (s.x_start, yt), (s.x_end, yt), (*_BLUE, 170), max(1, lw - 1), dash=14, gap=10)
        # baseline: straight fit through local samples, samples shown as dots (waviness)
        pts = _baseline_points(ln.binary, s.x_height, s.x_start, s.x_end)
        if len(pts) >= 3:
            k, m = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
        else:
            k, m = 0.0, float(s.core_bot)
        d.line([(s.x_start, y0 + k * s.x_start + m), (s.x_end, y0 + k * s.x_end + m)],
               fill=(*_BLUE, 255), width=lw + 1)
        r = max(4, round(5 * u))
        for cx, b in pts:
            d.ellipse([cx - r, y0 + b - r, cx + r, y0 + b + r], fill=(*_BLUE, 255),
                      outline=(*_PAPER, 255), width=2)
        baselines.append((i, yb, s))
        # slant guides: upright reference (dotted) vs measured slant, spread along the line
        L = 2.1 * s.x_height
        dx = L * math.tan(math.radians(s.slant))
        span = s.x_end - s.x_start
        for j in range(4):
            x = s.x_start + span * (0.1 + 0.27 * j)
            yy = y0 + k * x + m
            _dashed(d, (x, yy), (x, yy - L), (*_NEUTRAL, 200), lw, dash=6, gap=5)
            d.line([(x, yy), (x + dx, yy - L)], fill=(*_ORANGE, 255), width=lw + 1)
        # word gaps: bracket under the baseline
        yg = yb + 0.5 * s.x_height
        tick = 0.2 * s.x_height
        for ga, gb in _word_gap_spans(ln.binary, s.slant, s.x_height, s.core_bot):
            if gb - ga < 4:
                continue
            d.line([(ga, yg), (gb, yg)], fill=(*_AQUA, 255), width=lw)
            d.line([(ga, yg - tick), (ga, yg + tick)], fill=(*_AQUA, 255), width=lw)
            d.line([(gb, yg - tick), (gb, yg + tick)], fill=(*_AQUA, 255), width=lw)

    # gutter: baseline leaders, line-spacing arrows, line labels
    ax = W + round(0.13 * G)
    lx = W + round(0.26 * G)
    for i, yb, s in baselines:
        _dashed(d, (s.x_end + 6, yb), (ax, yb), (*_NEUTRAL, 110), 1, dash=6, gap=6)
    for (i, ya, sa), (_, yb2, _) in zip(baselines, baselines[1:]):
        _arrow(d, ax, ya, yb2, (*_NEUTRAL, 230), lw, head=round(12 * u))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), layer)
    t = ImageDraw.Draw(canvas)
    for (i, ya, sa), (_, yb2, _) in zip(baselines, baselines[1:]):
        t.text((ax + round(10 * u), (ya + yb2) / 2), f"{(yb2 - ya) / xh:.1f}x", font=font,
               fill=_NEUTRAL, anchor="lm")
    for i, yb, s in baselines:
        cy = yb - s.x_height / 2
        rr = round(0.8 * fs)
        t.ellipse([lx - rr, cy - rr, lx + rr, cy + rr], outline=_INK, width=max(1, lw - 1))
        t.text((lx, cy), str(i), font=font, fill=_INK, anchor="mm")
        t.text((lx + rr + round(8 * u), cy), f"slant {s.slant:+.0f}°", font=font, fill=_INK, anchor="lm")

    # legend
    t.rectangle([0, 0, W + G, LEG - pad // 2], fill=(255, 255, 255))
    t.line([(0, LEG - pad // 2), (W + G, LEG - pad // 2)], fill=(214, 224, 240), width=2)
    t.text((pad, pad), "What was measured", font=font_t, fill=_INK, anchor="lt")
    nl = _num(metrics, "n_lines")
    nw = _num(metrics, "n_words")
    tw = t.textlength("What was measured", font=font_t)
    t.text((pad + tw + round(24 * u), pad + fs_title * 0.62), f"{nl or 0:.0f} lines · ~{nw or 0:.0f} words",
           font=font, fill=_SUB, anchor="ls")
    sl, ws, lsp = _num(metrics, "slant_deg"), _num(metrics, "word_spacing"), _num(metrics, "line_spacing")
    wav, xmm = _num(metrics, "baseline_waviness"), _num(metrics, "x_height_mm")
    ml, mt, mr = (_num(metrics, k) for k in ("margin_left", "margin_top", "margin_right"))
    lean = "" if sl is None else (" (leans right)" if sl > 0.5 else " (leans left)" if sl < -0.5 else " (upright)")
    items = [
        ("band", "Letter size (x-height band)", f"{xh:.0f} px" + (f" · {xmm:.1f} mm" if xmm else "")),
        ("baseline", "Baseline (fit + sample points)", "waviness " + ("—" if wav is None else f"{wav:.2f}")),
        ("slant", "Slant vs upright", "—" if sl is None else f"{sl:+.1f}°{lean}"),
        ("gap", "Word gaps", "—" if ws is None else f"{ws:.2f} x x-height on average"),
        ("spacing", "Line spacing (baseline to baseline)", "—" if lsp is None else f"{lsp:.2f} x x-height"),
        ("area", "Writing area · margins",
         "—" if ml is None else f"left {ml:.0%} · top {mt:.0%} · right {mr:.0%}"),
    ]
    colw = (W + G - 2 * pad) / 3
    gw, gh = round(2.4 * fs), round(1.6 * fs)
    for n, (kind, label, value) in enumerate(items):
        x = pad + (n % 3) * colw
        y = pad + round(1.5 * fs_title) + (n // 3) * row_h
        gx0, gy0, gx1, gy1 = x, y + round(0.15 * fs), x + gw, y + round(0.15 * fs) + gh
        if kind == "band":
            t.rectangle([gx0, gy0 + gh * 0.25, gx1, gy1], fill=(216, 230, 249))
            _dashed(t, (gx0, gy0 + gh * 0.25), (gx1, gy0 + gh * 0.25), _BLUE, max(1, lw - 1), 8, 6)
        elif kind == "baseline":
            t.line([(gx0, gy1 - 4), (gx1, gy1 - 4)], fill=_BLUE, width=lw + 1)
            for cx in (gx0 + gw * 0.3, gx0 + gw * 0.7):
                t.ellipse([cx - 6, gy1 - 10, cx + 6, gy1 + 2], fill=_BLUE, outline=_PAPER, width=2)
        elif kind == "slant":
            _dashed(t, (gx0 + gw * 0.35, gy1), (gx0 + gw * 0.35, gy0), _NEUTRAL, 1, 4, 4)
            t.line([(gx0 + gw * 0.35, gy1), (gx0 + gw * 0.75, gy0)], fill=_ORANGE, width=lw + 1)
        elif kind == "gap":
            ym = (gy0 + gy1) / 2
            t.line([(gx0 + 4, ym), (gx1 - 4, ym)], fill=_AQUA, width=lw)
            for xx in (gx0 + 4, gx1 - 4):
                t.line([(xx, ym - gh * 0.3), (xx, ym + gh * 0.3)], fill=_AQUA, width=lw)
        elif kind == "spacing":
            _arrow(t, gx0 + gw / 2, gy0, gy1, _NEUTRAL, lw, head=round(9 * u))
        elif kind == "area":
            t.rectangle([gx0, gy0, gx1, gy1], fill=(236, 239, 245))
            for p, q in [((gx0, gy0), (gx1, gy0)), ((gx1, gy0), (gx1, gy1)),
                         ((gx1, gy1), (gx0, gy1)), ((gx0, gy1), (gx0, gy0))]:
                _dashed(t, p, q, _NEUTRAL, 1, 6, 4)
        tx = gx1 + round(14 * u)
        t.text((tx, y), label, font=font, fill=_SUB, anchor="lt")
        t.text((tx, y + round(1.25 * fs)), value, font=font, fill=_INK, anchor="lt")
    return np.array(canvas.convert("RGB"))[:, :, ::-1].copy()
