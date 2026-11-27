"""Step 3a: train the feature-based model (gradient boosting on page measurements). CPU, ~1-2 min.

The 5% verification split is not touched here.

Two routes per trait, chosen by writer-grouped cross-validation on the training set:
  * "via_categories": predict the 7 graphology categories, then apply the rulebook.
  * "direct": a classifier trained straight on the trait label.
Output: models/features_model.joblib, models/features_training_report.json
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from hwa.graphology import FEATURE_CATS, TRAITS, traits_from_categories

ROOT = Path(__file__).resolve().parent
SEED = 2026
DROP = {"image", "error", "x_height_mm"}


def make_clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=15, l2_regularization=1.0,
                                          class_weight="balanced", random_state=SEED)


def cv_predict(X, y, groups, n_splits=5):
    """Out-of-fold predictions with writer-grouped folds."""
    pred = np.empty(len(y), dtype=y.dtype)
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, te in folds.split(X, y, groups):
        if len(np.unique(y[tr])) == 1:
            pred[te] = y[tr][0]
            continue
        m = make_clf().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def scores(y, p):
    maj = np.bincount(y).argmax()
    return {"accuracy": round(accuracy_score(y, p), 3),
            "balanced_accuracy": round(balanced_accuracy_score(y, p), 3),
            "majority_baseline_accuracy": round(float((y == maj).mean()), 3)}


def main():
    t0 = time.time()
    ds = pd.read_csv(ROOT / "data" / "dataset.csv", dtype={"writer": str})
    split = pd.read_csv(ROOT / "data" / "split.csv", dtype={"writer": str})
    feats = pd.read_csv(ROOT / "data" / "features.csv")
    if "error" in feats:
        bad = feats["error"].notna()
        print(f"feature extraction failed on {bad.sum()} pages (excluded)")
        feats = feats[~bad]
    # Labels and measurements share some column names (e.g. word_spacing is a label category AND a
    # measured value), so never merge the two tables: look the measurements up by image instead.
    feats = feats.drop_duplicates("image").set_index("image")
    feature_cols = [c for c in feats.columns if c not in DROP]
    df = ds.merge(split[["form", "split"]], on="form")
    df = df[df.image.isin(feats.index)]
    tr = df[df.split == "train"].reset_index(drop=True)
    X = feats.loc[tr.image, feature_cols].to_numpy(float)
    groups = tr["writer"].to_numpy()
    print(f"training on {len(tr)} pages / {tr.writer.nunique()} writers, {len(feature_cols)} features")

    report = {"n_train_pages": len(tr), "n_train_writers": int(tr.writer.nunique()),
              "feature_cols": feature_cols, "categories": {}, "traits": {}}
    cat_models, oof_cats = {}, {}
    for cat in FEATURE_CATS:
        y = tr[cat].to_numpy(int)
        oof = cv_predict(X, y, groups)
        oof_cats[cat] = oof
        report["categories"][cat] = scores(y, oof)
        cat_models[cat] = make_clf().fit(X, y)
        print(f"  category {cat:14s} {report['categories'][cat]}")

    trait_models, choice = {}, {}
    via = pd.DataFrame([traits_from_categories({c: int(oof_cats[c][i]) for c in FEATURE_CATS})
                        for i in range(len(tr))])
    for t in TRAITS:
        y = tr[t].to_numpy(int)
        s_via = scores(y, via[t].to_numpy(int))
        oof = cv_predict(X, y, groups)
        s_dir = scores(y, oof)
        trait_models[t] = make_clf().fit(X, y) if len(np.unique(y)) > 1 else None
        choice[t] = "direct" if s_dir["balanced_accuracy"] > s_via["balanced_accuracy"] else "via_categories"
        report["traits"][t] = {"cv_via_categories": s_via, "cv_direct": s_dir, "chosen": choice[t]}
        print(f"  trait {t:22s} via={s_via['balanced_accuracy']:.3f} direct={s_dir['balanced_accuracy']:.3f} "
              f"-> {choice[t]}")

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"feature_cols": feature_cols, "category_models": cat_models,
                 "trait_models": trait_models, "trait_route": choice,
                 "train_writers": sorted(set(groups))}, ROOT / "models" / "features_model.joblib")
    report["train_seconds"] = round(time.time() - t0)
    (ROOT / "models" / "features_training_report.json").write_text(json.dumps(report, indent=2))
    print(f"saved models/features_model.joblib ({report['train_seconds']}s)")


if __name__ == "__main__":
    main()
