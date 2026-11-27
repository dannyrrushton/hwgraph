"""Step 2: measure every labeled page -> data/features.csv (CPU, parallel, resumable).

~2.5 s per page per core: 1,460 pages take ~4 min on 16 cores.

    python extract_features.py --workers 16
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PAGES = ROOT / "data" / "pages"
OUT = ROOT / "data" / "features.csv"


def work(img):
    from hwa.graph_features import page_vector
    try:
        _, f = page_vector(PAGES / img)
        return {"image": img, **f}
    except Exception as e:  # keep going; train scripts drop failed rows
        return {"image": img, "error": repr(e)[:200]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    ds = pd.read_csv(ROOT / "data" / "dataset.csv")
    done = set(pd.read_csv(OUT).image) if OUT.exists() else set()
    todo = [i for i in ds.image if i not in done]
    print(f"{len(done)} done, {len(todo)} to go, {a.workers} workers", flush=True)
    t0, buf = time.time(), []
    with Pool(a.workers) as pool:
        for n, row in enumerate(pool.imap_unordered(work, todo, chunksize=2), 1):
            buf.append(row)
            if n % 50 == 0 or n == len(todo):
                pd.DataFrame(buf).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                buf = []
                el = time.time() - t0
                print(f"{n}/{len(todo)}  {el/60:.1f} min, ~{el/n*(len(todo)-n)/60:.1f} min left", flush=True)
