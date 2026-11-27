"""Feature vector for the graphology model: Layer-1 geometry + raw ink statistics +
the legacy HBPA measurements (the quantities the labels were derived from)."""
from __future__ import annotations

import contextlib
import importlib
import io

import cv2
import numpy as np

from . import graphology_legacy as legacy
from .features import extract_features
from .ingest import ingest, load_gray

LEGACY_NAMES = ["legacy_baseline_angle", "legacy_top_margin", "legacy_letter_size",
                "legacy_line_spacing", "legacy_word_spacing", "legacy_pen_pressure", "legacy_slant_angle"]


def legacy_features(bgr: np.ndarray) -> dict[str, float]:
    importlib.reload(legacy)  # the legacy code keeps state in module globals
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            vals = legacy.start(bgr.copy())
        return dict(zip(LEGACY_NAMES, map(float, vals)))
    except Exception:
        return {k: float("nan") for k in LEGACY_NAMES}


def ink_stats(raw_gray: np.ndarray, ink_mask: np.ndarray) -> dict[str, float]:
    """Darkness of the ORIGINAL pixels under the ink mask (pen-pressure proxies)."""
    ink = raw_gray[ink_mask > 0].astype(np.float32)
    bg = raw_gray[ink_mask == 0].astype(np.float32)
    if ink.size == 0:
        return {"ink_raw_mean": np.nan, "ink_raw_p10": np.nan, "ink_contrast": np.nan}
    return {"ink_raw_mean": float(255 - ink.mean()),
            "ink_raw_p10": float(255 - np.percentile(ink, 10)),
            "ink_contrast": float(np.median(bg) - np.median(ink))}


def page_vector(path, dpi: float | None = None):
    """Returns (page, features dict). Page is the hwa Page (for overlays)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    page = ingest(path)
    feats = extract_features(page, dpi=dpi)
    raw = load_gray(path)
    if raw.shape == page.binary.shape and abs(page.skew_deg) < 0.05:
        mask = page.binary
    else:  # skew removed: recompute a mask aligned with the unrotated raw image
        from .ingest import binarize, normalize_illumination
        mask = binarize(normalize_illumination(raw))
    feats.update(ink_stats(raw, mask))
    feats.update(legacy_features(bgr))
    H, W = bgr.shape[:2]
    feats["page_aspect"] = H / W
    return page, feats
