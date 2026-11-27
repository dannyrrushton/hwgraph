"""Synthetic handwriting-like pages with KNOWN geometric parameters.

These are not realistic handwriting. They exist so Layer 1 can be tested against
ground truth (did we measure the slant we applied?) before real data arrives.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

WORDS = ("the quick brown fox jumps over a lazy dog while seven wizards "
         "quietly hum jazz and bold ravens glide above misty hills each "
         "morning people write letters about small things that matter").split()

FONTS = [cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX]


def sample_params(rng: np.random.Generator) -> dict:
    return {
        "slant_deg": float(rng.uniform(-20, 35)),
        "line_direction_deg": float(rng.uniform(-4, 4)),
        "font_scale": float(rng.uniform(0.9, 1.8)),
        "thickness": int(rng.integers(1, 5)),
        "word_gap_em": float(rng.uniform(0.4, 1.6)),   # extra gap between words, x font height
        "line_gap_em": float(rng.uniform(1.6, 3.2)),   # baseline-to-baseline, x font height
        "size_jitter": float(rng.uniform(0.0, 0.25)),
        "baseline_jitter": float(rng.uniform(0.0, 0.35)),
        "margin_left": float(rng.uniform(0.04, 0.2)),
        "margin_drift_px": float(rng.uniform(-4, 6)),
        "ink_gray": int(rng.integers(10, 110)),
        "font": int(rng.integers(0, len(FONTS))),
    }


def render(params: dict, rng: np.random.Generator, size=(1700, 2200), n_lines=12) -> np.ndarray:
    W, H = size
    page = np.full((H, W), 255, np.uint8)
    font = FONTS[params["font"]]
    fs = params["font_scale"]
    (_, base_h), _ = cv2.getTextSize("x", font, fs, params["thickness"])
    em = 2.2 * base_h
    t = math.tan(math.radians(params["slant_deg"]))
    y_base = int(0.08 * H + em)
    for li in range(n_lines):
        if y_base > H - 0.06 * H:
            break
        strip_h = int(3 * em)
        strip = np.zeros((strip_h, W), np.uint8)  # ink mask
        x = int(params["margin_left"] * W + li * params["margin_drift_px"])
        by = int(2 * em)
        while True:
            word = WORDS[int(rng.integers(len(WORDS)))]
            s = fs * (1 + rng.normal(0, params["size_jitter"]))
            s = max(0.4, s)
            (tw, _), _ = cv2.getTextSize(word, font, s, params["thickness"])
            if x + tw > W * 0.92:
                break
            dy = int(rng.normal(0, params["baseline_jitter"]) * base_h)
            cv2.putText(strip, word, (x, by + dy), font, s, 255, params["thickness"], cv2.LINE_AA)
            x += tw + int(params["word_gap_em"] * em)
        # Slant: tops lean right by slant_deg (shear about the baseline).
        M = np.float32([[1, -t, t * by], [0, 1, 0]])
        strip = cv2.warpAffine(strip, M, (W, strip_h), flags=cv2.INTER_LINEAR)
        y0 = y_base - by
        region = page[max(0, y0): y0 + strip_h]
        mask = strip[: region.shape[0]].astype(np.float32) / 255.0
        ink = params["ink_gray"]
        region[:] = (region * (1 - mask) + ink * mask).astype(np.uint8)
        y_base += int(params["line_gap_em"] * em)

    # Line direction: rotate the whole sheet (positive = lines rise to the right).
    M = cv2.getRotationMatrix2D((W / 2, H / 2), params["line_direction_deg"], 1.0)
    page = cv2.warpAffine(page, M, (W, H), borderValue=255)
    # Paper texture + uneven lighting.
    noise = rng.normal(0, 6, page.shape)
    yy, xx = np.mgrid[0:H, 0:W]
    light = 20 * (xx / W) + 10 * (yy / H)
    page = np.clip(page.astype(np.float32) + noise - light, 0, 255).astype(np.uint8)
    return page


def generate(out_dir: str | Path, n: int = 40, n_writers: int | None = None, seed: int = 0) -> Path:
    """Write n images + params.jsonl. Writers share a base style with per-sample variation."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_writers = n_writers or max(1, n // 4)
    writers = [sample_params(rng) for _ in range(n_writers)]
    with open(out / "params.jsonl", "w") as fh:
        for i in range(n):
            wid = i % n_writers
            p = dict(writers[wid])
            # Same writer, different day: small variation.
            p["slant_deg"] += float(rng.normal(0, 2))
            p["line_direction_deg"] = float(rng.uniform(-4, 4))
            p["word_gap_em"] = max(0.3, p["word_gap_em"] + float(rng.normal(0, 0.1)))
            img = render(p, rng)
            name = f"synth_{i:04d}.png"
            cv2.imwrite(str(out / name), img)
            fh.write(json.dumps({"sample_id": name, "writer_id": f"W{wid:03d}", **p}) + "\n")
    return out
