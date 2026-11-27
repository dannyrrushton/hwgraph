# hwgraph: graphology model training pipeline

Trains a model that takes a handwriting page image and outputs a JSON analysis: standard handwriting
measurements, 7 graphology categories, and 8 graphology personality traits.

> Graphology has not been shown to predict personality. This reproduces a graphology labeling
> scheme; it does not measure psychology.

## Quick start (GPU machine)

```bash
# 1. PyTorch for your CUDA version (https://pytorch.org/get-started/locally/), then:
pip install -r requirements.txt

# 2. Everything end to end
bash run_all.sh                      # or run the steps below one at a time
```

| Step | Command | Hardware | Time (approx.) |
|---|---|---|---|
| 1. Data | `python prepare_data.py` | network | ~5 GB download |
| 2. Measurements | `python extract_features.py --workers 16` | CPU | ~2.5 s/page/core |
| 3a. Feature model | `python train_features.py` | CPU | 1–2 min |
| 3b. Deep model | `python train_deep.py` | GPU | 20–40 min (DINOv2-base, 24 GB) |
| 4. Proof of concept | `python verify.py` | either | ~1 min |
| Ingest one image | `python analyze.py <image>` | either | seconds |

## Data

`prepare_data.py` downloads and assembles everything:

| What | Source | Notes |
|---|---|---|
| Page images | Hugging Face [`radhakrishnadeshpande/iam-pagelevel`](https://huggingface.co/datasets/radhakrishnadeshpande/iam-pagelevel) | 1,539 IAM pages, cropped to the handwriting |
| Form → writer | IAM `forms.txt` (GitHub, pinned commit) | needed for writer-disjoint split |
| Graphology labels | [HBPA](https://github.com/CODERdotEXE/HBPA) `label_list` (MIT, pinned commit) | not on Hugging Face; checksum-verified |

Copies of both label files ship in `data/labels/`.

**Labels.** Each page has 7 graphology categories (baseline, top margin, letter size, line spacing,
word spacing, pen pressure, slant). The 8 traits are computed from those by fixed rules, listed in
`hwa/graphology.py`. The categories came from HBPA's image-processing script with fixed thresholds,
and a person confirmed or corrected each slant reading. The traits are therefore a function of
handwriting geometry, so a model can learn them well. High accuracy shows the model reproduces this
labeling scheme, nothing more.

**Matching.** HBPA names files `<writer>-<k>.png`. `prepare_data.py` maps that to the k-th IAM form
of the writer. I checked this mapping: per-writer page counts agree for 643 of 658 writers, and
recomputed baseline angles agree well above chance. The 14 writers that don't match are dropped,
leaving 1,460 labeled pages from 643 writers.

**Split.** 95% train (1,387 pages / 611 writers) and 5% verification (73 pages / 32 writers),
split **by writer**, so verification writers are never seen in training. The split is deterministic
(`--seed 2026`). `train_deep.py` takes a further 10% of the *training* writers for early stopping.
It never reads the verification split.

**License.** IAM is for non-commercial research only; register at
https://fki.tic.heia-fr.ch/databases/iam-handwriting-database.

## Models

**Feature model** (`train_features.py`). Gradient boosting on 36 page measurements. For each trait
it picks, by writer-grouped cross-validation, either a direct classifier or "predict the 7
categories, then apply the rules".

**Deep model** (`train_deep.py`). The page is resized by a fixed 0.5 factor, which keeps absolute
letter size (some labels depend on it). Random crops centred on ink go through a Hugging Face vision
backbone (default `facebook/dinov2-base`). The page measurements are concatenated in, because crops
can't see page-level properties like margins. Outputs are 7 softmax heads and 8 sigmoid heads.
At inference the logits are averaged over 12 crops.

Training setup:
- Class-weighted losses and AdamW, with separate learning rates for the backbone and the heads.
- Backbone frozen for the first 2 epochs.
- Cosine learning-rate schedule, mixed precision, early stopping.

Augmentation is photometric only. Flips, rotations and shear would change the slant and baseline labels.

Useful flags:
```bash
python train_deep.py --backbone facebook/dinov2-large --batch 16
python train_deep.py --no-features          # image only
python train_deep.py --grad-ckpt            # less GPU memory
python train_deep.py --max-pages 50 --epochs 1   # quick smoke run
```

## Output JSON (`analyze.py`)

```bash
python analyze.py data/pages/<form>.png                 # auto: ensemble if both models exist
python analyze.py page.png --model deep --out r.json --overlay qa.png --dpi 300
```

```jsonc
{
  "image_id": "<form id>",
  "models_used": ["features", "deep"],
  "dataset_record": {"writer_id": "<id>", "split": "verification", "writer_seen_in_training": false,
                     "categories_correct": "6/7", "traits_correct": "8/8"},   // only for dataset images
  "metrics": {"slant_deg": {"value": 12.0, "description": "..."}, "...": "27 measurements"},
  "legacy_graphology_metrics": {"legacy_baseline_angle": 0.12, "...": "7 HBPA measurements"},
  "graphology_features": {"slant": {"predicted": "...", "confidence": 0.81, "probabilities": {}, "actual": "...", "correct": true}},
  "personality_traits": {"emotional_stability": {"predicted": "stable", "value": 1, "probability_observed": 0.88,
                         "method": "classifier", "actual": "stable", "correct": true}},
  "qa": {"lines_detected": 10, "words_estimated": 84, "page_rotation_removed_deg": 0.0},
  "disclaimer": "..."
}
```

`verify.py` runs this on all 73 verification pages. It writes one JSON per page to `results/` and
prints accuracy, balanced accuracy and the majority-class baseline for every category and trait.
Compare against the baseline. Several traits are rare: lack of discipline is 4% positive, poor
concentration 6%, non-communicativeness 7%. Accuracy alone flatters those.

## Measurement notes (`hwa/`)

- `ingest.py`: lighting correction, Sauvola+Otsu binarization, scanner-edge removal, deskew, line segmentation.
- `features.py`: slant (Vinciarelli–Luettin contiguous-run shear search), x-height, baseline, spacing,
  margins, stroke width, connectedness. Checked against synthetic pages with known parameters
  (`hwa/synth.py`): slant r=0.99, line direction r=0.99, spacing r≈0.93–0.95, waviness r=0.96.
- `graphology_legacy.py`: Python 3 port of HBPA's extractor (the measurements the labels came from).
  The original prompted a person to confirm slant; the port accepts the automatic reading.
- `overlay.py`: `--overlay` QA image (red = baseline, orange = x-height top, green = slant).

## Not tested here

All code was compiled and its data and inference paths exercised (cropping, model forward pass,
checkpoint loading, JSON output). Per your instructions, no model was trained. The first real
training run will be on your GPU machine.
