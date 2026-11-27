"""Step 1: download data and build the labeled dataset + 95/5 split.

Sources
  * Page images: Hugging Face dataset `radhakrishnadeshpande/iam-pagelevel`
    (1,539 IAM pages, cropped to the handwriting; file name = IAM form id). ~5 GB.
  * Writer ids: IAM `forms.txt` (form -> writer).                      [GitHub, pinned]
  * Graphology labels: HBPA `label_list` (github.com/CODERdotEXE/HBPA, MIT). [GitHub, pinned]
    Not on Hugging Face. Copies ship in data/labels/; downloads are verified by SHA-256.

Label mapping: HBPA keys are `<writer>-<k>.png` = k-th form of that writer in forms.txt order.
Checked against the IAM pages: per-writer page counts agree for 643/658 writers and recomputed
baseline angles agree far above chance. Writers whose counts differ are dropped.

Split: 95% train / 5% verification, BY WRITER (no writer appears in both).

Outputs: data/pages/*.png, data/dataset.csv, data/split.csv

    python prepare_data.py                 # everything
    python prepare_data.py --skip-download # rebuild CSVs from existing data/pages
"""
import argparse
import glob
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from hwa.graphology import FEATURE_CATS, TRAITS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
HF_DATASET = "radhakrishnadeshpande/iam-pagelevel"
LABEL_SOURCES = {
    "forms.txt": ("https://raw.githubusercontent.com/haywood/Handwriting-Recognition-System/"
                  "3c703221e207b7e958d248e929a019ccb6ba54f4/data/forms.txt",
                  "0f69f235ce649252709caa699bcfb93c9091e6bce39cc09c135b08672eac9dd0"),
    "label_list": ("https://raw.githubusercontent.com/CODERdotEXE/HBPA/"
                   "6958a4d60a1c47ff46b15ebd61d12b884cfbb8d4/label_list",
                   "2100e914ab8d28197f666387212672d514d8727f51f603edd07f723d91bfffdd"),
}
TRAIT_NAMES = list(TRAITS)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch_labels():
    d = DATA / "labels"
    d.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in LABEL_SOURCES.items():
        p = d / name
        if p.exists() and sha256(p) == digest:
            continue
        print(f"downloading {name}")
        urllib.request.urlretrieve(url, p)
        if sha256(p) != digest:
            raise RuntimeError(f"{name}: checksum mismatch, refusing to use it")


def fetch_pages(workers: int):
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq

    local = snapshot_download(HF_DATASET, repo_type="dataset", local_dir=DATA / "hf_iam_pagelevel",
                              max_workers=workers)
    pages = DATA / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(f"{local}/data/*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["image"]).to_pylist():
                out = pages / Path(r["image"]["path"]).name
                if not out.exists():
                    out.write_bytes(r["image"]["bytes"])
                n += 1
    print(f"{n} page images in {pages}")


def build(holdout: float, seed: int):
    lab_dir = DATA / "labels"
    forms = pd.DataFrame([l.split()[:2] for l in open(lab_dir / "forms.txt") if not l.startswith("#")],
                         columns=["form", "writer"])
    forms["k"] = forms.groupby("writer").cumcount()

    rows = [l.split() for l in open(lab_dir / "label_list") if l.strip()]
    lab = pd.DataFrame([r[:15] + [r[-1]] for r in rows], columns=list(FEATURE_CATS) + TRAIT_NAMES + ["key"])
    for c in list(FEATURE_CATS) + TRAIT_NAMES:
        lab[c] = lab[c].astype(float).astype(int)
    lab["writer"] = lab.key.str.split("-").str[0]
    lab["k"] = lab.key.str.split("-").str[1].str.replace(".png", "", regex=False).astype(int)

    n_iam, n_lab = forms.groupby("writer").size(), lab.groupby("writer").size()
    ok = n_iam.index[n_iam.eq(n_lab.reindex(n_iam.index))]
    df = forms[forms.writer.isin(ok)].merge(lab.drop(columns="key"), on=["writer", "k"])
    df["image"] = df.form + ".png"
    pages = DATA / "pages"
    if pages.exists():
        missing = ~df.image.map(lambda i: (pages / i).exists())
        if missing.any():
            print(f"warning: {missing.sum()} labeled pages missing from data/pages (dropped)")
            df = df[~missing]
    df = df[["form", "writer", "image"] + list(FEATURE_CATS) + TRAIT_NAMES]
    df.to_csv(DATA / "dataset.csv", index=False)

    rng = np.random.default_rng(seed)
    writers = df.writer.unique()
    rng.shuffle(writers)
    counts = df.groupby("writer").size()
    target, hold, n = int(round(holdout * len(df))), [], 0
    for w in writers:
        if n >= target:
            break
        hold.append(w)
        n += counts[w]
    df["split"] = np.where(df.writer.isin(hold), "verification", "train")
    df[["form", "writer", "image", "split"]].to_csv(DATA / "split.csv", index=False)

    tr, ve = df[df.split == "train"], df[df.split == "verification"]
    assert not set(tr.writer) & set(ve.writer)
    print(f"labeled pages: {len(df)} / {df.writer.nunique()} writers "
          f"(dropped {len(forms) - len(df)} pages: unmatched writers)")
    print(f"train:        {len(tr):5d} pages / {tr.writer.nunique()} writers ({len(tr)/len(df):.1%})")
    print(f"verification: {len(ve):5d} pages / {ve.writer.nunique()} writers ({len(ve)/len(df):.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    fetch_labels()
    if not a.skip_download:
        fetch_pages(a.workers)
    build(a.holdout, a.seed)
