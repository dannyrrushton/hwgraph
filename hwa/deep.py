"""Deep model shared by train_deep.py and analyze.py.

Page -> grayscale, resized by a FIXED factor (keeps absolute letter size, which some labels use)
     -> K crops centred on ink -> vision backbone (Hugging Face, e.g. DINOv2) -> embedding per crop
     -> [optional] concat standardised page measurements (margins, spacing, ... that crops can't see)
     -> heads: 7 graphology categories (softmax) + 8 traits (sigmoid)
Page prediction = mean of crop logits.

No flips / rotations / shear in augmentation: they would change slant and baseline labels.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
import torch
import torch.nn as nn

from .graphology import FEATURE_CATS, TRAITS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DeepConfig:
    backbone: str = "facebook/dinov2-base"
    scale: float = 0.5           # page resize factor (IAM pages are ~300 dpi)
    crop: int = 448              # crop side in px after scaling (multiple of 14 for DINOv2)
    eval_crops: int = 12         # crops averaged per page at inference
    feature_cols: list = field(default_factory=list)   # empty = image only
    feat_mean: list = field(default_factory=list)
    feat_std: list = field(default_factory=list)
    dropout: float = 0.2
    hidden: int = 512

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ image handling
def load_page(path, scale: float) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return g


def ink_points(gray: np.ndarray, step: int = 8) -> np.ndarray:
    """Coordinates (y, x) of ink on a coarse grid, used to centre crops on handwriting.
    Ignores a 3% border so scanner edges/shadows don't attract crops."""
    small = gray[::step, ::step]
    thr = min(200, int(np.percentile(small, 5)) + 40)
    m = small < thr
    by, bx = max(1, int(0.03 * m.shape[0])), max(1, int(0.03 * m.shape[1]))
    m[:by], m[-by:], m[:, :bx], m[:, -bx:] = False, False, False, False
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        ys, xs = np.array([small.shape[0] // 2]), np.array([small.shape[1] // 2])
    return np.stack([ys * step, xs * step], 1)


def crop_at(gray: np.ndarray, cy: int, cx: int, size: int) -> np.ndarray:
    H, W = gray.shape
    y0 = int(np.clip(cy - size // 2, 0, max(0, H - size)))
    x0 = int(np.clip(cx - size // 2, 0, max(0, W - size)))
    c = gray[y0:y0 + size, x0:x0 + size]
    if c.shape != (size, size):  # page smaller than crop: pad with paper white
        pad = np.full((size, size), 255, np.uint8)
        pad[:c.shape[0], :c.shape[1]] = c
        c = pad
    return c


def sample_crops(gray, pts, n, size, rng: np.random.Generator):
    idx = rng.integers(0, len(pts), n)
    return [crop_at(gray, *pts[i], size) for i in idx]


def grid_crops(gray, pts, n, size):
    """Deterministic crops for inference: evenly spaced quantiles of the ink points
    (sorted top-to-bottom, then left-to-right)."""
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sel = order[np.linspace(0, len(order) - 1, n).round().astype(int)]
    return [crop_at(gray, *pts[i], size) for i in sel]


def augment(c: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    c = c.astype(np.float32)
    c = (c - 128) * rng.uniform(0.8, 1.2) + 128 + rng.uniform(-20, 20)   # contrast / brightness
    if rng.random() < 0.3:
        c = cv2.GaussianBlur(c, (3, 3), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:
        c = c + rng.normal(0, 4, c.shape)
    return np.clip(c, 0, 255).astype(np.uint8)


def to_tensor(crops: list[np.ndarray]) -> torch.Tensor:
    x = torch.from_numpy(np.stack(crops)).float().div_(255.0)          # N,H,W
    x = x.unsqueeze(1).expand(-1, 3, -1, -1)                           # grayscale -> 3ch
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


# ------------------------------------------------------------------ model
class GraphologyNet(nn.Module):
    def __init__(self, cfg: DeepConfig, pretrained: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.cfg = cfg
        if pretrained:
            self.backbone = AutoModel.from_pretrained(cfg.backbone)
        else:
            self.backbone = AutoModel.from_config(AutoConfig.from_pretrained(cfg.backbone))
        dim = self.backbone.config.hidden_size
        n_feat = len(cfg.feature_cols)
        self.feat_proj = nn.Sequential(nn.Linear(n_feat, 128), nn.GELU()) if n_feat else None
        in_dim = 2 * dim + (128 if n_feat else 0)
        self.trunk = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(cfg.dropout),
                                   nn.Linear(in_dim, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout))
        self.cat_heads = nn.ModuleDict({c: nn.Linear(cfg.hidden, len(v)) for c, v in FEATURE_CATS.items()})
        self.trait_head = nn.Linear(cfg.hidden, len(TRAITS))

    def embed(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state      # B, 1+P, D
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)      # CLS + mean patch token

    def forward(self, x, feats=None):
        z = self.embed(x)
        if self.feat_proj is not None:
            z = torch.cat([z, self.feat_proj(feats)], dim=1)
        z = self.trunk(z)
        return {c: h(z) for c, h in self.cat_heads.items()}, self.trait_head(z)


def standardise(f: dict | np.ndarray, cfg: DeepConfig) -> np.ndarray:
    if not cfg.feature_cols:
        return np.zeros((0,), np.float32)
    v = np.array([f.get(c, np.nan) for c in cfg.feature_cols] if isinstance(f, dict) else f, np.float32)
    v = (v - np.array(cfg.feat_mean, np.float32)) / np.array(cfg.feat_std, np.float32)
    return np.nan_to_num(np.clip(v, -5, 5), nan=0.0).astype(np.float32)


@torch.no_grad()
def predict_page(model: GraphologyNet, path, feats: dict | None, device, batch: int = 12):
    """Average logits over cfg.eval_crops deterministic crops. Returns (cat_probs, trait_probs)."""
    cfg = model.cfg
    g = load_page(path, cfg.scale)
    crops = grid_crops(g, ink_points(g), cfg.eval_crops, cfg.crop)
    fv = torch.from_numpy(standardise(feats or {}, cfg)).to(device)
    cat_logits = {c: [] for c in FEATURE_CATS}
    trait_logits = []
    for i in range(0, len(crops), batch):
        x = to_tensor(crops[i:i + batch]).to(device)
        f = fv.unsqueeze(0).expand(len(x), -1) if cfg.feature_cols else None
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            cl, tl = model(x, f)
        for c in cl:
            cat_logits[c].append(cl[c].float())
        trait_logits.append(tl.float())
    cat_probs = {c: torch.cat(v).mean(0).softmax(-1).cpu().numpy() for c, v in cat_logits.items()}
    trait_probs = torch.cat(trait_logits).mean(0).sigmoid().cpu().numpy()
    return cat_probs, trait_probs
