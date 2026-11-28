"""Step 3b: train the deep model on GPU (fine-tunes a Hugging Face vision backbone).

Uses ONLY the 95% train split. 10% of its writers are held out as an internal validation set
for early stopping and model selection; the 5% verification split is never read here.

    python train_deep.py                                   # DINOv2-base, image + page measurements
    python train_deep.py --backbone facebook/dinov2-large --batch 16 --epochs 40
    python train_deep.py --no-features                     # image only

Outputs (models/deep/): model.pt, config.json, training_log.csv, training_report.json
Typical run: DINOv2-base, 30 epochs, one 24 GB GPU -> ~20-40 min.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset

from hwa.deep import (DeepConfig, GraphologyNet, augment, grid_crops, ink_points, load_page,
                      sample_crops, standardise, to_tensor)
from hwa.graphology import FEATURE_CATS, TRAITS, traits_from_categories

ROOT = Path(__file__).resolve().parent
TRAIT_NAMES = list(TRAITS)
CAT_NAMES = list(FEATURE_CATS)
FEATURE_DROP = {"image", "error", "x_height_mm"}


class PageCrops(Dataset):
    """Each item = one random crop from one page (pages repeated `crops_per_page` times/epoch)."""

    def __init__(self, df, pages, cfg, feats, crops_per_page, train, seed):
        self.df, self.cfg, self.feats, self.train = df.reset_index(drop=True), cfg, feats, train
        self.n = crops_per_page
        self.seed = seed
        self.cache = {}
        for img in self.df.image:  # cache scaled pages in RAM (~1-2 GB for all IAM pages at 0.5)
            g = load_page(pages / img, cfg.scale)
            self.cache[img] = (g, ink_points(g))

    def __len__(self):
        return len(self.df) * self.n

    def __getitem__(self, i):
        r = self.df.iloc[i // self.n]
        g, pts = self.cache[r.image]
        rng = np.random.default_rng((self.seed, i, torch.initial_seed() % 2**31))
        crop = sample_crops(g, pts, 1, self.cfg.crop, rng)[0]
        if self.train:
            crop = augment(crop, rng)
        x = to_tensor([crop])[0]
        f = torch.from_numpy(self.feats[r.image]) if self.cfg.feature_cols else torch.zeros(0)
        ycat = torch.tensor([int(r[c]) for c in CAT_NAMES])
        ytr = torch.tensor([float(r[t]) for t in TRAIT_NAMES])
        return x, f, ycat, ytr


def class_weights(y, n_classes):
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = np.where(cnt > 0, len(y) / (n_classes * np.maximum(cnt, 1)), 0.0)
    return torch.tensor(np.clip(w, 0, 20), dtype=torch.float32)


@torch.no_grad()
def evaluate(model, df, cache, feats, device, cfg):
    model.eval()
    cat_pred = {c: [] for c in CAT_NAMES}
    trait_prob = []
    for _, r in df.iterrows():
        g, pts = cache[r.image]
        x = to_tensor(grid_crops(g, pts, cfg.eval_crops, cfg.crop)).to(device)
        f = torch.from_numpy(feats[r.image]).to(device).unsqueeze(0).expand(len(x), -1) if cfg.feature_cols else None
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            cl, tl = model(x, f)
        for c in CAT_NAMES:
            cat_pred[c].append(int(cl[c].float().mean(0).argmax()))
        trait_prob.append(tl.float().mean(0).sigmoid().cpu().numpy())
    trait_prob = np.array(trait_prob)
    out = {"categories": {}, "traits_head": {}, "traits_rules": {}}
    for c in CAT_NAMES:
        out["categories"][c] = balanced_accuracy_score(df[c], cat_pred[c])
    rules = pd.DataFrame([traits_from_categories({c: cat_pred[c][i] for c in CAT_NAMES}) for i in range(len(df))])
    for j, t in enumerate(TRAIT_NAMES):
        y = df[t].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        out["traits_head"][t] = balanced_accuracy_score(y, trait_prob[:, j] > 0.5)
        out["traits_rules"][t] = balanced_accuracy_score(y, rules[t])
    vals = list(out["categories"].values()) + [max(out["traits_head"][t], out["traits_rules"][t])
                                                 for t in out["traits_head"]]
    out["score"] = float(np.mean(vals))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="facebook/dinov2-base")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--crop", type=int, default=448)
    ap.add_argument("--crops-per-page", type=int, default=8)
    ap.add_argument("--eval-crops", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5, help="backbone learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--freeze-epochs", type=int, default=2, help="train heads only for the first N epochs")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--no-features", action="store_true", help="image only (ignore data/features.csv)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less GPU memory)")
    ap.add_argument("--max-pages", type=int, default=0, help="debug: limit pages")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(ROOT / "models" / "deep"))
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: no CUDA device found - this will be very slow on CPU")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ds = pd.read_csv(ROOT / "data" / "dataset.csv", dtype={"writer": str})
    sp = pd.read_csv(ROOT / "data" / "split.csv", dtype={"writer": str})
    df = ds.merge(sp[["form", "split"]], on="form")
    df = df[df.split == "train"].reset_index(drop=True)     # verification split never used here
    if a.max_pages:
        df = df.sample(n=min(a.max_pages, len(df)), random_state=a.seed).reset_index(drop=True)

    # page measurements (optional fusion input)
    cfg = DeepConfig(backbone=a.backbone, scale=a.scale, crop=a.crop, eval_crops=a.eval_crops)
    fpath = ROOT / "data" / "features.csv"
    feats = {}
    if not a.no_features and fpath.exists():
        fdf = pd.read_csv(fpath)
        if "error" in fdf:
            fdf = fdf[fdf["error"].isna()]
        df = df[df.image.isin(fdf.image)].reset_index(drop=True)
        cols = [c for c in fdf.columns if c not in FEATURE_DROP and fdf[c].notna().mean() > 0.5]
        tr_f = fdf[fdf.image.isin(df.image)][cols]
        cfg.feature_cols = cols
        cfg.feat_mean = tr_f.median().fillna(0).tolist()
        cfg.feat_std = (tr_f.quantile(0.75) - tr_f.quantile(0.25)).replace(0, 1).fillna(1).tolist()
        feats = {r.image: standardise(r[cols].to_numpy(float), cfg) for _, r in fdf.iterrows()}
        print(f"fusing {len(cols)} page measurements")
    elif not a.no_features:
        print("data/features.csv not found -> image-only model (run extract_features.py to enable fusion)")

    # internal validation split by writer (from the TRAIN split only)
    rng = np.random.default_rng(a.seed)
    writers = df.writer.unique(); rng.shuffle(writers)
    val_w = set(writers[: max(1, int(round(a.val_frac * len(writers))))])
    tr_df, va_df = df[~df.writer.isin(val_w)], df[df.writer.isin(val_w)]
    print(f"train {len(tr_df)} pages / {tr_df.writer.nunique()} writers | "
          f"internal val {len(va_df)} pages / {va_df.writer.nunique()} writers | device {device}")

    pages = ROOT / "data" / "pages"
    tr_set = PageCrops(tr_df, pages, cfg, feats, a.crops_per_page, True, a.seed)
    va_cache = {img: (g := load_page(pages / img, cfg.scale), ink_points(g)) for img in va_df.image}
    loader = DataLoader(tr_set, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        pin_memory=device.type == "cuda", drop_last=True, persistent_workers=a.workers > 0)

    model = GraphologyNet(cfg).to(device)
    if a.grad_ckpt and hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()
    cat_w = {c: class_weights(tr_df[c].to_numpy(int), len(FEATURE_CATS[c])).to(device) for c in CAT_NAMES}
    pos = tr_df[TRAIT_NAMES].mean().clip(0.01, 0.99).to_numpy()
    trait_pw = torch.tensor((1 - pos) / pos, dtype=torch.float32).clamp(max=20).to(device)
    ce = {c: nn.CrossEntropyLoss(weight=cat_w[c], label_smoothing=0.05) for c in CAT_NAMES}
    bce = nn.BCEWithLogitsLoss(pos_weight=trait_pw)

    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr},
                             {"params": head_params, "lr": a.head_lr}], weight_decay=a.weight_decay)
    total = a.epochs * len(loader)
    warm = max(1, len(loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    log, best, bad = [], -1.0, 0
    for ep in range(1, a.epochs + 1):
        frozen = ep <= a.freeze_epochs
        for p in model.backbone.parameters():
            p.requires_grad = not frozen
        model.train(); t0 = time.time(); run = 0.0
        for x, f, ycat, ytr in loader:
            x, ycat, ytr = x.to(device, non_blocking=True), ycat.to(device), ytr.to(device)
            f = f.to(device) if cfg.feature_cols else None
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                cl, tl = model(x, f)
                loss = sum(ce[c](cl[c].float(), ycat[:, i]) for i, c in enumerate(CAT_NAMES))
                loss = loss + bce(tl.float(), ytr)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        ev = evaluate(model, va_df, va_cache, feats, device, cfg)
        row = {"epoch": ep, "loss": run / len(loader), "val_score": ev["score"], "frozen": frozen,
               "secs": round(time.time() - t0)}
        row.update({f"val_{c}": round(v, 3) for c, v in ev["categories"].items()})
        log.append(row)
        pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
        print(f"epoch {ep:3d} loss {row['loss']:.3f} val_score {ev['score']:.3f} ({row['secs']}s)"
              f"{' [backbone frozen]' if frozen else ''}", flush=True)
        if ev["score"] > best:
            best, bad = ev["score"], 0
            route = {t: ("head" if ev["traits_head"].get(t, 0) >= ev["traits_rules"].get(t, 0) else "rules")
                     for t in TRAIT_NAMES}
            # fp16 weights halve the file (it ships via Git LFS); loading casts back to fp32
            sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
            torch.save({"state_dict": sd, "config": cfg.to_dict(), "trait_route": route,
                        "train_writers": sorted(df.writer.unique()), "weights_dtype": "float16"},
                       out / "model.pt")
            (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
            (out / "training_report.json").write_text(json.dumps(
                {"best_epoch": ep, "internal_val": ev, "trait_route": route,
                 "n_train_pages": len(tr_df), "n_val_pages": len(va_df),
                 "n_train_writers": int(df.writer.nunique()), "args": vars(a)}, indent=2, default=float))
        elif not frozen:
            bad += 1
            if bad >= a.patience:
                print(f"early stop (no improvement for {a.patience} epochs)")
                break
    print(f"best internal-val score {best:.3f} -> {out/'model.pt'}")


if __name__ == "__main__":
    main()
