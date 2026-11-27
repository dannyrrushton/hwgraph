"""Step 4: proof of concept on the 5% verification split (writers never seen in training).

Runs the ingestion engine on every verification page, writes one JSON per page to results/,
and prints accuracy vs. a majority-class baseline.

    python verify.py                    # best available model
    python verify.py --model features   # or deep / ensemble
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score

import analyze as eng
from hwa.graphology import FEATURE_CATS, TRAITS

ROOT = Path(__file__).resolve().parent


def sc(t, p):
    t, p = pd.Series(t), pd.Series(p)
    return {"accuracy": round(accuracy_score(t, p), 3),
            "balanced_accuracy": round(balanced_accuracy_score(t, p), 3),
            "majority_baseline_accuracy": round(float((t == t.mode()[0]).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="auto", choices=["auto", "features", "deep", "ensemble"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    models = eng.load_models(a.model)
    ds = pd.read_csv(ROOT / "data" / "dataset.csv", dtype={"writer": str})
    sp = pd.read_csv(ROOT / "data" / "split.csv", dtype={"writer": str})
    ve = ds.merge(sp[["form", "split"]], on="form").query("split == 'verification'")
    if a.limit:
        ve = ve.head(a.limit)
    for m in models:
        assert not set(ve.writer) & m.train_writers, f"writer leakage in {m.name} model!"
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    rows = []
    for i, (_, r) in enumerate(ve.iterrows(), 1):
        _, res = eng.analyze(ROOT / "data" / "pages" / r.image, models)
        (out / f"{r.form}.json").write_text(json.dumps(res, indent=2, default=str))
        row = {"form": r.form}
        for c in FEATURE_CATS:
            row[f"{c}_pred"] = res["graphology_features"][c]["predicted"]
            row[f"{c}_true"] = FEATURE_CATS[c][int(r[c])]
        for t in TRAITS:
            row[f"{t}_pred"] = res["personality_traits"][t]["value"]
            row[f"{t}_true"] = int(r[t])
        rows.append(row)
        print(f"  {i}/{len(ve)} {r.form}", end="\r", flush=True)
    df = pd.DataFrame(rows)
    rep = {"models": [m.name for m in models], "n_pages": len(df), "n_writers": int(ve.writer.nunique()),
           "categories": {c: sc(df[f"{c}_true"], df[f"{c}_pred"]) for c in FEATURE_CATS},
           "traits": {t: sc(df[f"{t}_true"], df[f"{t}_pred"]) for t in TRAITS}}
    print(f"\nverification: {len(df)} pages, {ve.writer.nunique()} unseen writers, models={rep['models']}\n")
    print(f"{'':24s} {'acc':>6s} {'bal_acc':>8s} {'majority':>9s}")
    for grp in ("categories", "traits"):
        for k, s in rep[grp].items():
            print(f"{k:24s} {s['accuracy']:6.3f} {s['balanced_accuracy']:8.3f} {s['majority_baseline_accuracy']:9.3f}")
        print()
    rep["mean_trait_accuracy"] = round(float(np.mean([s["accuracy"] for s in rep["traits"].values()])), 3)
    (out / "verification_report.json").write_text(json.dumps(rep, indent=2))
    df.to_csv(out / "verification_predictions.csv", index=False)
    print(f"per-page JSON in {out}/, summary in {out/'verification_report.json'}")


if __name__ == "__main__":
    main()
