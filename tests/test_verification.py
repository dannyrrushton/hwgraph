"""Validation tests on the held-out 5% verification split (writers never seen in training).

    pytest -v tests/                              # everything available
    HWGRAPH_MODEL=deep pytest -v tests/           # features | deep | ensemble | auto (default)
    HWGRAPH_VERIFY_LIMIT=10 pytest tests/         # quick run on the first 10 pages

Groups
  1. Split integrity     always runs (needs data/dataset.csv + data/split.csv)
  2. Leakage             trained models never saw a verification writer
  3. Output contract     every verification page yields a complete, well-formed JSON analysis
  4. Performance         predictions beat chance by a margin (thresholds below, overridable)

Groups 2-4 skip if no trained model exists; 3-4 also skip if data/pages/ is missing.
A report is written to results/test_verification_report.json.

Thresholds are deliberately modest: 73 pages is a small sample (roughly +/-0.06 noise on a
balanced accuracy), and some traits have only 2-5 positive examples in the split.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
import analyze as eng  # noqa: E402
from hwa.graphology import FEATURE_CATS, TRAITS  # noqa: E402

PAGES = ROOT / "data" / "pages"
MODEL_CHOICE = os.environ.get("HWGRAPH_MODEL", "auto")
LIMIT = int(os.environ.get("HWGRAPH_VERIFY_LIMIT", "0"))

# Performance thresholds (override with environment variables)
CAT_MARGIN = float(os.environ.get("HWGRAPH_CAT_MARGIN", "0.10"))        # mean bal-acc above chance, categories
TRAIT_MIN_BAL_ACC = float(os.environ.get("HWGRAPH_TRAIT_MIN", "0.60"))  # mean bal-acc, evaluable traits
MIN_CLASS_COUNT = int(os.environ.get("HWGRAPH_MIN_CLASS", "3"))         # per class, to score a label
HOLDOUT_FRACTION, HOLDOUT_TOL = 0.05, 0.01


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def labeled():
    ds_p, sp_p = ROOT / "data" / "dataset.csv", ROOT / "data" / "split.csv"
    if not (ds_p.exists() and sp_p.exists()):
        pytest.skip("run prepare_data.py first")
    ds = pd.read_csv(ds_p, dtype={"writer": str})
    sp = pd.read_csv(sp_p, dtype={"writer": str})
    return ds.merge(sp[["form", "split"]], on="form")


@pytest.fixture(scope="module")
def verification(labeled):
    ve = labeled[labeled.split == "verification"].reset_index(drop=True)
    return ve.head(LIMIT) if LIMIT else ve


@pytest.fixture(scope="module")
def models():
    have = eng.FEATURES_MODEL.exists() or eng.DEEP_MODEL.exists()
    if not have:
        pytest.skip("no trained model in models/ (run train_features.py and/or train_deep.py)")
    try:
        return eng.load_models(MODEL_CHOICE)
    except SystemExit as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def results(verification, models):
    """Run the ingestion engine once per verification page; shared by all output/perf tests."""
    if not PAGES.exists():
        pytest.skip("data/pages/ missing (run prepare_data.py)")
    jdir = ROOT / "results" / "verification"
    jdir.mkdir(parents=True, exist_ok=True)
    out = []
    for i, (_, r) in enumerate(verification.iterrows(), 1):
        _, res = eng.analyze(PAGES / r.image, models)
        (jdir / f"{r.form}.json").write_text(json.dumps(res, indent=2, default=str))
        out.append((r, res))
        print(f"\r  analyzed {i}/{len(verification)} verification pages", end="", file=sys.__stderr__, flush=True)
    print(file=sys.__stderr__)
    return out


@pytest.fixture(scope="module")
def scores(results, models):
    """Per-label metrics on the verification split, plus a report file."""
    rep = {"models": [m.name for m in models], "n_pages": len(results),
           "thresholds": {"category_margin_over_chance": CAT_MARGIN, "trait_min_balanced_accuracy": TRAIT_MIN_BAL_ACC,
                          "min_examples_per_class": MIN_CLASS_COUNT},
           "categories": {}, "traits": {}}
    for c, classes in FEATURE_CATS.items():
        y = [classes[int(r[c])] for r, _ in results]
        p = [res["graphology_features"][c]["predicted"] for _, res in results]
        rep["categories"][c] = _score(y, p, len(classes))
    for t in TRAITS:
        y = [int(r[t]) for r, _ in results]
        p = [res["personality_traits"][t]["value"] for _, res in results]
        rep["traits"][t] = _score(y, p, 2)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "test_verification_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def _score(y, p, n_classes):
    y, p = pd.Series(y), pd.Series(p)
    counts = y.value_counts()
    present = counts[counts >= MIN_CLASS_COUNT]
    evaluable = len(present) >= 2
    mask = y.isin(present.index)
    return {
        "accuracy": round(float((y == p).mean()), 3),
        "majority_baseline_accuracy": round(float(counts.iloc[0] / len(y)), 3),
        "balanced_accuracy": round(float(balanced_accuracy_score(y[mask], p[mask])), 3) if evaluable else None,
        "chance_balanced_accuracy": round(1 / len(present), 3) if evaluable else None,
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "evaluable": evaluable,
    }


# ------------------------------------------------------------------ 1. split integrity
def test_split_is_about_5_percent(labeled):
    frac = (labeled.split == "verification").mean()
    assert abs(frac - HOLDOUT_FRACTION) <= HOLDOUT_TOL, f"verification fraction {frac:.3f}"


def test_split_is_writer_disjoint(labeled):
    tr = set(labeled.loc[labeled.split == "train", "writer"])
    ve = set(labeled.loc[labeled.split == "verification", "writer"])
    assert ve and not (tr & ve), f"writers in both splits: {sorted(tr & ve)[:10]}"


def test_every_page_assigned_once(labeled):
    assert labeled.form.is_unique
    assert set(labeled.split) == {"train", "verification"}


def test_verification_labels_valid(verification):
    for c, classes in FEATURE_CATS.items():
        assert verification[c].isin(list(classes)).all(), c
    for t in TRAITS:
        assert verification[t].isin([0, 1]).all(), t


def test_verification_images_present(verification):
    if not PAGES.exists():
        pytest.skip("data/pages/ missing")
    missing = [i for i in verification.image if not (PAGES / i).exists()]
    assert not missing, f"missing images: {missing[:5]}"


# ------------------------------------------------------------------ 2. leakage
def test_models_never_saw_verification_writers(models, verification):
    ve = set(verification.writer)
    for m in models:
        leaked = ve & m.train_writers
        assert not leaked, f"{m.name} model trained on verification writers: {sorted(leaked)[:10]}"
        assert m.train_writers, f"{m.name} model has no recorded training writers"


# ------------------------------------------------------------------ 3. output contract
TOP_KEYS = {"source", "image_id", "models_used", "dataset_record", "metrics", "legacy_graphology_metrics",
            "graphology_features", "personality_traits", "qa", "disclaimer"}


def _no_nan(o, path="$"):
    if isinstance(o, float):
        assert math.isfinite(o), f"non-finite number at {path}"
    elif isinstance(o, dict):
        for k, v in o.items():
            _no_nan(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            _no_nan(v, f"{path}[{i}]")


def test_json_structure(results):
    for r, res in results:
        assert TOP_KEYS <= set(res), f"{r.form}: missing {TOP_KEYS - set(res)}"
        json.loads(json.dumps(res, default=str))            # serialisable
        _no_nan(res)                                        # NaN must be emitted as null
        assert set(res["metrics"]) == set(eng.STANDARD_METRICS), r.form
        assert set(res["graphology_features"]) == set(FEATURE_CATS), r.form
        assert set(res["personality_traits"]) == set(TRAITS), r.form


def test_dataset_record_marks_unseen_writer(results):
    for r, res in results:
        rec = res["dataset_record"]
        assert rec is not None, f"{r.form}: ground truth not attached"
        assert rec["split"] == "verification" and rec["writer_id"] == r.writer, r.form
        assert rec["writer_seen_in_training"] is False, r.form


def test_category_probabilities_valid(results):
    for r, res in results:
        for c, v in res["graphology_features"].items():
            probs = v["probabilities"]
            assert set(probs) == set(FEATURE_CATS[c].values()), f"{r.form}/{c}"
            assert abs(sum(probs.values()) - 1) < 0.01, f"{r.form}/{c}: probs sum {sum(probs.values())}"
            assert v["predicted"] == max(probs, key=probs.get), f"{r.form}/{c}: predicted != argmax"
            assert 0 <= v["confidence"] <= 1


def test_trait_fields_valid(results):
    for r, res in results:
        for t, v in res["personality_traits"].items():
            assert v["value"] in (0, 1), f"{r.form}/{t}"
            p = v["probability_observed"]
            assert p is None or 0 <= p <= 1, f"{r.form}/{t}"
            if p is not None:
                assert v["value"] == int(p >= 0.5), f"{r.form}/{t}: value inconsistent with probability"
            ps = v["probability_from_categories"]
            assert ps is not None and 0 <= ps <= 1, f"{r.form}/{t}: rule probability missing or out of range"


def test_metrics_physically_plausible(results):
    """Catches segmentation failures (e.g. scanner edges read as ink)."""
    bad = []
    for r, res in results:
        m = {k: v["value"] for k, v in res["metrics"].items()}
        checks = {
            "n_lines>=2": (m["n_lines"] or 0) >= 2,
            "n_words>=10": (m["n_words"] or 0) >= 10,
            "x_height_px in [8,150]": m["x_height_px"] is not None and 8 <= m["x_height_px"] <= 150,
            "|slant|<=60": m["slant_deg"] is not None and abs(m["slant_deg"]) <= 60,
            "|line_direction|<=15": abs(m["line_direction_deg"] or 0) <= 15,
            "margins in [0,1]": all(0 <= (m[k] or 0) <= 1 for k in ("margin_left", "margin_right", "margin_top")),
            "line_spacing in [1,15]": m["line_spacing"] is None or 1 <= m["line_spacing"] <= 15,
            "baseline_waviness<1": m["baseline_waviness"] is None or m["baseline_waviness"] < 1,
        }
        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            bad.append((r.form, failed))
    # allow a few hard pages; more than 10% means the measurement pipeline is broken
    assert len(bad) <= max(1, int(0.10 * len(results))), f"implausible metrics on {len(bad)} pages: {bad[:8]}"


def test_analysis_is_deterministic(results, models):
    r, first = results[0]
    _, again = eng.analyze(PAGES / r.image, models)
    assert json.dumps(first, sort_keys=True, default=str) == json.dumps(again, sort_keys=True, default=str)


# ------------------------------------------------------------------ 4. performance
def test_categories_beat_chance(scores):
    rows = {c: s for c, s in scores["categories"].items() if s["evaluable"]}
    assert rows, "no category has enough examples to score"
    gain = np.mean([s["balanced_accuracy"] - s["chance_balanced_accuracy"] for s in rows.values()])
    detail = {c: (s["balanced_accuracy"], s["chance_balanced_accuracy"]) for c, s in rows.items()}
    assert gain >= CAT_MARGIN, f"mean gain over chance {gain:.3f} < {CAT_MARGIN} (bal_acc, chance): {detail}"


def test_traits_beat_chance(scores):
    rows = {t: s for t, s in scores["traits"].items() if s["evaluable"]}
    assert rows, "no trait has enough positives and negatives to score"
    mean = np.mean([s["balanced_accuracy"] for s in rows.values()])
    detail = {t: s["balanced_accuracy"] for t, s in rows.items()}
    assert mean >= TRAIT_MIN_BAL_ACC, f"mean trait balanced accuracy {mean:.3f} < {TRAIT_MIN_BAL_ACC}: {detail}"


def test_no_trait_collapsed_to_one_class(scores, results):
    """A trait predicted identically for every page while the truth varies = degenerate model."""
    collapsed = []
    for t, s in scores["traits"].items():
        if not s["evaluable"]:
            continue
        preds = {res["personality_traits"][t]["value"] for _, res in results}
        if len(preds) == 1:
            collapsed.append(t)
    assert not collapsed, f"constant predictions for: {collapsed}"
