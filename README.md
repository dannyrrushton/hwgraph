# hwgraph: graphology model training pipeline

Trains a model that takes a handwriting page image and outputs a JSON analysis: standard handwriting
measurements, 7 graphology categories, and 8 graphology personality traits.

> Graphology has not been shown to predict personality. This reproduces a graphology labeling
> scheme; it does not measure psychology.

## Demo: one handwriting page in, one analysis out

No training and no technical knowledge needed. You need a computer with internet access for the
first run, and about 2 GB of free disk space.

### Step 1: install Python (once)

Download **Python 3.12** from <https://www.python.org/downloads/> and install it.
On Windows, tick **"Add python.exe to PATH"** on the first screen of the installer.

### Step 2: download this project

On this GitHub page, click the green **Code** button, then **Download ZIP**. Unzip the file
(Windows: right-click → *Extract All*; Mac: double-click it).

### Step 3: start the demo

- **Windows:** open the unzipped folder and double-click **`start_demo.bat`**. If Windows asks
  whether to run it, choose *More info* → *Run anyway*.
- **Mac:** open the *Terminal* app, type `bash ` (with a space), drag **`start_demo.sh`** from the
  unzipped folder into the Terminal window, and press Enter.
- **Linux:** in a terminal, run `bash start_demo.sh` from the project folder.

The first time, it sets everything up. This takes 5–10 minutes and is only needed once. Your web
browser then opens the demo and reads the sample page straight away; its results appear after a
few seconds while the models load. To stop the demo, close the black command window.

### The sample page: `demo01.png`

`demo01.png` is a real scanned page from the IAM handwriting dataset (form `c06-095`). It's eight
lines of neat, slightly right-leaning print in pencil, copying a short passage that begins
*"That's how I got into all this trouble."* The writer was in the held-out test group, so the
models never saw any of this person's handwriting during training.

Expected result: all 7 categories and all 8 traits match the dataset's labels.

| Category | Prediction | Confidence |
|---|---|---|
| Baseline | descending | 0.56 |
| Top margin | medium or bigger | 0.63 |
| Letter size | medium | 0.86 |
| Line spacing | medium | 0.58 |
| Word spacing | small | 0.40 |
| Pen pressure | light | 1.00 |
| Slant | a little inclined | 0.85 |

Traits: not emotionally stable, high or average mental energy, modest, not harmonious; no lack of
discipline, poor concentration, non-communicativeness or social isolation. Measurements: slant
18.5°, 8 lines, about 57 words.

### Trying your own handwriting

Drop a photo or scan of a handwritten page onto the image box and press **Analyze**. For best
results, use one full page of unlined paper with several lines of writing, photographed straight on
in even light. The models learned from scanned pages, so phone photos with shadows or ruled lines
will be less reliable.

### What the results mean

- **Measurement map:** the page with every measurement drawn where it was taken. The legend on top
  gives the page's values.
  - Each line's letter-size band is shaded blue. Its baseline is a solid blue line, with dots where
    it was sampled; dots off the line show a wavy baseline.
  - Orange strokes show the slant against dotted upright guides.
  - Aqua brackets under the line mark the gaps between words.
  - The right-hand column numbers each line with its slant, and the arrows give the line spacing.
  - The dashed box is the writing area; the shaded strips outside it are the margins.
- **Categories:** 7 graphology readings of the page, each with a confidence from 0 to 1.
- **Trait heat-map:** 8 graphology personality traits as tiles. Most are worked out from the
  categories by fixed rules; one uses a trained classifier. Deeper violet means the trait is more
  likely, and the percentage is its probability. Tiles between 40% and 60% get a dashed
  *borderline* outline. Hover over a tile (or tab to it) to see the rule behind it. The same
  numbers are in *Trait details as a table*. A borderline trait can show just over 50% and still
  be predicted "not observed": the prediction uses each category's single most likely reading,
  while the percentage weighs every possible reading.
- **Full JSON:** every number, for download.

Graphology has not been shown to predict personality. The traits reproduce the labeling scheme the
models were trained on, not real psychological measures.

### If something goes wrong

- *"Python 3.11, 3.12 or 3.13 is needed"*: install Python 3.12 (step 1). On Windows, re-run the
  installer, choose *Modify*, and make sure *Add to PATH* is ticked.
- *Setup stopped part way*: check your internet connection and start the demo again. It picks up
  where it stopped.
- *The browser didn't open*: go to <http://127.0.0.1:7860> yourself.
- *Start completely fresh*: delete the `.venv` folder inside the project and start the demo again.

### For developers

```bash
git lfs install                       # models are stored with Git LFS (pacman/brew/apt install git-lfs)
git clone git@github.com:dannyrrushton/hwgraph.git && cd hwgraph
bash setup.sh                         # or: pip install -r requirements-demo.txt into any venv

.venv/bin/python demo.py              # terminal report for demo01.png
.venv/bin/python demo.py page.png     # any image
.venv/bin/python demo.py --web        # browser UI at http://127.0.0.1:7860
```

`setup.sh` / `setup.bat` create `.venv`, install CPU-only PyTorch and `requirements-demo.txt`, and
run `fetch_models.py`. That script replaces Git LFS pointer files (from *Download ZIP* or a clone
without git-lfs) with the real models, checked by SHA-256. scikit-learn is pinned to 1.9.1, the
version that saved the feature model.

The terminal mode saves the full JSON and the measurement map to `results/demo/`. `--model
features|deep|ensemble` picks the model (default: ensemble). If the image is a dataset page
(including `demo01.png`), both modes show the true labels and whether the writer was seen in
training. With `data/` downloaded, the web UI also lists other verification pages as examples.

The deep model is stored in half precision (175 MB instead of 350 MB). Verification scores are
identical to the full-precision weights. `train_deep.py` saves in half precision too.

## Hosted demo (Cloudflare Containers)

The web demo runs at **https://demo.rushtontechnica.com**. It's kept separate from the main site:
the main site is untouched, and the demo answers only at that subdomain. Files are in
`deploy/cloudflare/`:

| File | What it does |
|---|---|
| `Dockerfile` | Image built from the repo root. It has CPU-only PyTorch, the models, and the DINOv2 config baked in, so nothing is fetched at runtime (about 3 GB). |
| `src/index.ts` | A Worker that sends every request to one shared container on a `standard-4` instance (4 vCPU, 12 GiB). While the container wakes up, page loads get a "Warming up" page that reloads itself. |
| `wrangler.jsonc` | Serves only the custom domain `demo.rushtontechnica.com`; the `*.workers.dev` URL is off. |

The container runs `demo.py --web --server`. That mode loads the models and analyzes the sample
before it accepts visitors, keeps at most 24 cached results, and limits uploads to 15 MB.

**Cost.** This needs the Workers Paid plan ($5/month). The container sleeps after 15 idle minutes,
and nothing is charged while it sleeps. While it's awake, it costs about $0.11/hour, mostly for
memory; CPU is billed only while it computes. The first visit after a sleep or a deploy takes
about 45–60 seconds to warm up. After that, the sample shows in about 2 seconds, and an uploaded
page takes about 15 seconds.

**Redeploy** after changing the demo (Docker must be running):

```bash
cd deploy/cloudflare
npm install                 # once
npx wrangler login          # once per machine
npx wrangler deploy         # builds and uploads the image, then updates the Worker
npx wrangler tail           # live logs
```

Each deploy gets its own container, named after the Worker version. A new image takes effect
straight away: the next visitor sees the warm-up page while it starts. The previous container
sleeps after its 15 idle minutes.

The link is public: anyone who has it can use the demo. The models and `demo01.png` come from the
IAM dataset, which is licensed for non-commercial research only.

## Training from scratch (GPU machine)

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
                         "probability_from_categories": 0.81,
                         "method": "classifier", "actual": "stable", "correct": true}},
  "qa": {"lines_detected": 10, "words_estimated": 84, "page_rotation_removed_deg": 0.0},
  "disclaimer": "..."
}
```

`verify.py` runs this on all 73 verification pages. It writes one JSON per page to `results/` and
prints accuracy, balanced accuracy and the majority-class baseline for every category and trait.
Compare against the baseline. Several traits are rare: lack of discipline is 4% positive, poor
concentration 6%, non-communicativeness 7%. Accuracy alone flatters those.

## Validation tests (`tests/test_verification.py`)

```bash
pytest -v tests/                          # after training; uses the best available model
HWGRAPH_MODEL=deep pytest -v tests/       # features | deep | ensemble
HWGRAPH_VERIFY_LIMIT=10 pytest tests/     # quick run on 10 pages
```

All tests use only the 5% verification split (writers never seen in training).

| Group | What it checks |
|---|---|
| Split integrity | split is ~5%; no writer in both splits; labels valid; images present |
| Leakage | each trained model's recorded training writers exclude every verification writer |
| Output contract | every page yields complete JSON: all 27 metrics, 7 categories, 8 traits; probabilities sum to 1 and argmax matches the prediction; no NaN; ground truth attached and marked as an unseen writer; output is deterministic |
| Plausibility | measurements are physically sensible (≥2 lines, x-height 8–150 px, \|slant\| ≤ 60°, ...) on ≥90% of pages |
| Performance | categories: mean balanced accuracy ≥ chance + 0.10; traits: mean balanced accuracy ≥ 0.60; no trait collapsed to a single predicted class |

Labels with fewer than 3 examples per class in the split aren't scored. Thresholds can be
overridden with `HWGRAPH_CAT_MARGIN`, `HWGRAPH_TRAIT_MIN` and `HWGRAPH_MIN_CLASS`. Per-label
metrics are written to `results/test_verification_report.json`.

Before training, only the split-integrity tests run; the rest skip. I checked the suite against
a deliberately untrained placeholder model: it passes the integrity, leakage, output and
plausibility tests and fails all three performance tests.

## Measurement notes (`hwa/`)

- `ingest.py`: lighting correction, Sauvola+Otsu binarization, scanner-edge removal, deskew, line segmentation.
- `features.py`: slant (Vinciarelli–Luettin contiguous-run shear search), x-height, baseline, spacing,
  margins, stroke width, connectedness. Checked against synthetic pages with known parameters
  (`hwa/synth.py`): slant r=0.99, line direction r=0.99, spacing r≈0.93–0.95, waviness r=0.96.
- `graphology_legacy.py`: Python 3 port of HBPA's extractor (the measurements the labels came from).
  The original prompted a person to confirm slant; the port accepts the automatic reading.
- `overlay.py`: `--overlay` QA image (red = baseline, orange = x-height top, green = slant), and the
  annotated measurement map the demo shows (`measurement_overlay`).

## Shipped models

`models/` holds the trained feature model and deep model (DINOv2-base). On the 73 verification pages
(32 writers never seen in training), the ensemble passes all 15 validation tests. Category balanced
accuracy ranges from 0.55 (slant) to 0.89 (line spacing). Traits are weaker: `lack_of_discipline`
scores below chance and `mental_energy` barely above it. Retraining overwrites these files.

The models were trained on IAM, and `demo01.png` is an IAM page (form c06-095). IAM is licensed for
non-commercial research only.
