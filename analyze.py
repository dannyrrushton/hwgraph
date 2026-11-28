"""Ingestion engine: one handwriting image in -> one JSON analysis out.

    python analyze.py data/pages/c03-096f.png                     # JSON to stdout
    python analyze.py page.jpg --out result.json --overlay qa.png
    python analyze.py page.png --model features|deep|ensemble      # default: best available

JSON contains
  metrics                    standard handwriting measurements (slant, size, spacing, margins, ...)
  legacy_graphology_metrics  the 7 raw HBPA measurements the labels were derived from
  graphology_features        7 graphology categories: prediction, confidence, probabilities
  personality_traits         8 traits: prediction, probability, method
  ground truth               if the image is in data/dataset.csv: actual labels, correct/incorrect,
                             and whether the writer was seen in training
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from hwa.features import FEATURE_DOCS  # noqa: E402
from hwa.graph_features import LEGACY_NAMES, page_vector  # noqa: E402
from hwa.graphology import (FEATURE_CATS, TRAITS, trait_probs_from_categories, trait_text,  # noqa: E402
                            traits_from_categories)

FEATURES_MODEL = ROOT / "models" / "features_model.joblib"
DEEP_MODEL = ROOT / "models" / "deep" / "model.pt"

DESCRIPTIONS = dict(FEATURE_DOCS)
DESCRIPTIONS.update({
    "ink_raw_mean": "Mean darkness of ink pixels in the original scan (0-255); pen-pressure proxy",
    "ink_contrast": "Background minus ink brightness (0-255)",
})
STANDARD_METRICS = ["slant_deg", "slant_std_deg", "line_direction_deg", "baseline_waviness",
                    "line_angle_std_deg", "x_height_px", "x_height_mm", "size_variability",
                    "word_spacing", "letter_spacing", "line_spacing", "stroke_width", "stroke_width_px",
                    "ink_darkness", "ink_raw_mean", "ink_contrast", "connectedness", "pieces_per_word",
                    "loops_per_word", "margin_left", "margin_right", "margin_top", "margin_left_drift",
                    "margin_left_std", "ink_density", "n_lines", "n_words"]


def _num(v, nd=3):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


# ------------------------------------------------------------------ model wrappers
class FeaturesModel:
    name = "features"

    def __init__(self, path=FEATURES_MODEL):
        import joblib
        self.b = joblib.load(path)
        self.train_writers = set(self.b["train_writers"])

    def predict(self, path, f):
        X = np.array([[f.get(c, np.nan) for c in self.b["feature_cols"]]], float)
        cats = {}
        for c, m in self.b["category_models"].items():
            p = np.zeros(len(FEATURE_CATS[c]))
            p[m.classes_.astype(int)] = m.predict_proba(X)[0]
            cats[c] = p
        traits = {}
        for t in TRAITS:
            m = self.b["trait_models"].get(t)
            if self.b["trait_route"][t] == "direct" and m is not None and 1 in m.classes_:
                traits[t] = (float(m.predict_proba(X)[0][list(m.classes_).index(1)]), "classifier")
            else:
                traits[t] = (None, "rules")
        return cats, traits


class DeepModel:
    name = "deep"

    def __init__(self, path=DEEP_MODEL, device=None):
        import torch
        from hwa.deep import DeepConfig, GraphologyNet
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.cfg = DeepConfig(**ck["config"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = GraphologyNet(self.cfg, pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.route = ck["trait_route"]
        self.train_writers = set(ck["train_writers"])

    def predict(self, path, f):
        from hwa.deep import predict_page
        cat_p, trait_p = predict_page(self.model, path, f, self.device)
        traits = {t: ((float(trait_p[j]), "classifier") if self.route[t] == "head" else (None, "rules"))
                  for j, t in enumerate(TRAITS)}
        return cat_p, traits


def _is_lfs_pointer(p: Path) -> bool:
    """A clone without git-lfs leaves a ~130-byte text stub where the model file should be."""
    with open(p, "rb") as fh:
        return fh.read(40).startswith(b"version https://git-lfs")


def load_models(which):
    for p in (FEATURES_MODEL, DEEP_MODEL):
        if p.exists() and _is_lfs_pointer(p):
            sys.exit(f"{p.relative_to(ROOT)} is a Git LFS pointer, not the model. "
                     "Install git-lfs, then run: git lfs install && git lfs pull")
    avail = {"features": FEATURES_MODEL.exists(), "deep": DEEP_MODEL.exists()}
    if which == "auto":
        which = "ensemble" if all(avail.values()) else ("deep" if avail["deep"] else "features")
    names = ["features", "deep"] if which == "ensemble" else [which]
    missing = [n for n in names if not avail[n]]
    if missing:
        sys.exit(f"model(s) not found: {missing}. Train first (see README).")
    return [FeaturesModel() if n == "features" else DeepModel() for n in names]


def combine(models, path, f):
    """Average category probabilities across models; average trait probabilities where every model
    has a trait classifier, otherwise derive the trait from the predicted categories by rule.

    Every trait also gets a probability from the category probabilities pushed through the rules
    (trait_probs_from_categories). It is reported, not used to decide: on the verification split,
    deciding by it (or averaging it with any available classifier) did not beat this scheme and
    under-predicts traits whose rule needs two conditions at once."""
    outs = [m.predict(path, f) for m in models]
    cats = {c: np.mean([o[0][c] for o in outs], axis=0) for c in FEATURE_CATS}
    codes = {c: int(np.argmax(p)) for c, p in cats.items()}
    rule = traits_from_categories(codes)
    soft = trait_probs_from_categories(cats)
    traits = {}
    for t in TRAITS:
        probs = [o[1][t][0] for o in outs if o[1][t][0] is not None]
        if probs and len(probs) == len(outs):
            p = float(np.mean(probs)); traits[t] = (int(p >= 0.5), p, "classifier", soft[t])
        else:
            traits[t] = (rule[t], None, "rules_from_predicted_categories", soft[t])
    return cats, traits


# ------------------------------------------------------------------ main entry
# sample pages shipped in the repo root, renamed from their IAM form id
DEMO_PAGES = {"demo01.png": "c06-095.png"}


def ground_truth(image_name):
    ds_p, sp_p = ROOT / "data" / "dataset.csv", ROOT / "data" / "split.csv"
    if not (ds_p.exists() and sp_p.exists()):
        return None
    ds = pd.read_csv(ds_p, dtype={"writer": str}).merge(
        pd.read_csv(sp_p, dtype={"writer": str})[["form", "split"]], on="form")
    row = ds[ds.image == DEMO_PAGES.get(image_name, image_name)]
    return None if row.empty else row.iloc[0]


def analyze(path, models, dpi=None):
    page, f = page_vector(path, dpi=dpi)
    cats_p, traits_p = combine(models, path, f)
    cats = {}
    for c, p in cats_p.items():
        code = int(np.argmax(p))
        cats[c] = {"predicted": FEATURE_CATS[c][code], "confidence": _num(p[code]),
                   "probabilities": {FEATURE_CATS[c][i]: _num(v) for i, v in enumerate(p)}}
    traits = {t: {"predicted": trait_text(t, v), "value": v, "probability_observed": _num(p),
                  "probability_from_categories": _num(ps), "method": m}
              for t, (v, p, m, ps) in traits_p.items()}

    gt = ground_truth(Path(path).name)
    record = None
    if gt is not None:
        for c in FEATURE_CATS:
            cats[c]["actual"] = FEATURE_CATS[c][int(gt[c])]
            cats[c]["correct"] = cats[c]["predicted"] == cats[c]["actual"]
        for t in TRAITS:
            traits[t]["actual"] = trait_text(t, int(gt[t]))
            traits[t]["correct"] = traits[t]["value"] == int(gt[t])
        record = {"writer_id": gt["writer"], "split": gt["split"],
                  "writer_seen_in_training": any(gt["writer"] in m.train_writers for m in models),
                  "categories_correct": f"{sum(v['correct'] for v in cats.values())}/{len(cats)}",
                  "traits_correct": f"{sum(v['correct'] for v in traits.values())}/{len(traits)}"}

    result = {
        "source": str(path),
        "image_id": Path(path).stem,
        "models_used": [m.name for m in models],
        "dataset_record": record,
        "metrics": {k: {"value": _num(f.get(k)), "description": DESCRIPTIONS.get(k, "")} for k in STANDARD_METRICS},
        "legacy_graphology_metrics": {k: _num(f.get(k)) for k in LEGACY_NAMES},
        "graphology_features": cats,
        "personality_traits": traits,
        "qa": {"lines_detected": int(f.get("n_lines") or 0), "words_estimated": int(f.get("n_words") or 0),
               "page_rotation_removed_deg": _num(page.skew_deg, 2)},
        "disclaimer": ("Graphology has not been shown to predict personality. These outputs reproduce the "
                       "HBPA graphology labeling scheme, not validated psychological measures."),
    }
    return page, result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--model", default="auto", choices=["auto", "features", "deep", "ensemble"])
    ap.add_argument("--out", help="write JSON here (default: stdout)")
    ap.add_argument("--overlay", help="write a QA image (lines, baselines, slant)")
    ap.add_argument("--dpi", type=float, help="scan resolution; enables x_height_mm")
    a = ap.parse_args()
    page, res = analyze(a.image, load_models(a.model), dpi=a.dpi)
    js = json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if a.out:
        Path(a.out).write_text(js); print(f"wrote {a.out}", file=sys.stderr)
    else:
        print(js)
    if a.overlay:
        import cv2
        from hwa.overlay import debug_overlay
        cv2.imwrite(a.overlay, debug_overlay(page))


if __name__ == "__main__":
    main()
