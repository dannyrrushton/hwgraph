"""Demo: one handwriting document in, one analysis out.

    python demo.py                           # analyze the sample page demo01.png
    python demo.py page.png                  # readable report in the terminal; saves JSON + overlay
    python demo.py page.png --model features # features | deep | ensemble | auto (default)
    python demo.py --web                     # browser UI (needs gradio); opens with demo01.png loaded

Non-technical users: run start_demo.bat (Windows) or start_demo.sh (macOS/Linux) instead; they set
everything up and open the browser UI. The models ship in the repo via Git LFS, so no training is
needed. Outputs go to results/demo/.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze import analyze, load_models  # noqa: E402

OUT_DIR = ROOT / "results" / "demo"
SAMPLE = ROOT / "demo01.png"   # IAM form c06-095, a verification-split writer the models never saw
KEY_METRICS = ["slant_deg", "x_height_px", "word_spacing", "line_spacing", "baseline_waviness",
               "ink_raw_mean", "margin_left", "n_lines", "n_words"]


def example_pages(n=6):
    """The shipped sample page, plus verification pages (unseen writers) if the dataset is downloaded."""
    out = [str(SAMPLE)] if SAMPLE.exists() else []
    sp, pages = ROOT / "data" / "split.csv", ROOT / "data" / "pages"
    if sp.exists() and pages.is_dir():
        forms = pd.read_csv(sp).query("split == 'verification'").form
        out += [str(p) for f in forms if f != "c06-095" and (p := pages / f"{f}.png").exists()]
    return out[:n]


def run(image, models, dpi=None, overlay_ext=".png"):
    """Analyze one image; save JSON and QA overlay to results/demo/. Returns (result, json_path, overlay_path)."""
    import cv2
    from hwa.overlay import measurement_overlay
    page, res = analyze(image, models, dpi=dpi)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(image).stem
    js, ov = OUT_DIR / f"{stem}.json", OUT_DIR / f"{stem}_overlay{overlay_ext}"
    js.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    params = [cv2.IMWRITE_WEBP_QUALITY, 90] if overlay_ext == ".webp" else []   # webp: ~5x smaller
    cv2.imwrite(str(ov), measurement_overlay(page, {k: v["value"] for k, v in res["metrics"].items()}), params)
    return res, js, ov


RULES_NOTE = ("Probability: from a trained trait classifier where one is used, otherwise the chance "
              "the graphology rules give the trait when every combination of category readings is "
              "weighed by its probability. Rule-based predictions apply the rules to the single most "
              "likely reading of each category, so near 0.5 the two can disagree.")


def _trait_prob(d):
    """(probability, short method label) for display."""
    if d["probability_observed"] is not None:
        return d["probability_observed"], "classifier"
    return d["probability_from_categories"], "rules"


def _bar(p, width=20):
    n = round((p or 0) * width)
    return "█" * n + "·" * (width - n)


def _mark(d):
    return "" if "correct" not in d else ("  ✓" if d["correct"] else f"  ✗ actual: {d['actual']}")


# ------------------------------------------------------------------ terminal
def report(res):
    out = [f"Document: {res['source']}", f"Models:   {', '.join(res['models_used'])}"]
    rec = res["dataset_record"]
    if rec:
        seen = "seen" if rec["writer_seen_in_training"] else "NOT seen"
        out.append(f"Dataset:  writer {rec['writer_id']} ({rec['split']} split, {seen} in training); "
                   f"{rec['categories_correct']} categories and {rec['traits_correct']} traits correct")
    q = res["qa"]
    out += ["", f"Detected {q['lines_detected']} lines, ~{q['words_estimated']} words; "
                f"rotation removed {q['page_rotation_removed_deg']}°", "", "MEASUREMENTS"]
    for k in KEY_METRICS:
        m = res["metrics"][k]
        out.append(f"  {k:<18} {m['value']!s:>8}   {m['description']}")
    out += ["", "GRAPHOLOGY CATEGORIES"]
    for c, d in res["graphology_features"].items():
        out.append(f"  {c:<14} {d['predicted']:<34} {_bar(d['confidence'])} {d['confidence']:.2f}{_mark(d)}")
    out += ["", "PERSONALITY TRAITS (graphology rules)"]
    for t, d in res["personality_traits"].items():
        p, how = _trait_prob(d)
        out.append(f"  {t:<22} {d['predicted']:<18} {_bar(p, 10)} {p:.2f}  {how:<11}{_mark(d)}")
    out += ["", RULES_NOTE, "", res["disclaimer"]]
    return "\n".join(out)


# ------------------------------------------------------------------ web
def _w(s):
    return str(s).replace("_", " ")


def _md_tables(res):
    rec = res["dataset_record"]
    head = ""
    if rec:
        seen = "seen" if rec["writer_seen_in_training"] else "**not seen**"
        head = (f"Dataset page: writer {rec['writer_id']}, {rec['split']} split, {seen} in training. "
                f"Correct: {rec['categories_correct']} categories, {rec['traits_correct']} traits.\n\n")
    has_gt = rec is not None
    gt_col = " | Actual" if has_gt else ""
    gt_sep = " | ---" if has_gt else ""

    def gt(d):
        return f" | {'✓' if d['correct'] else '✗ ' + _w(d['actual'])}" if has_gt else ""

    cats = [f"| Category | Prediction | Confidence{gt_col} |", f"| --- | --- | ---{gt_sep} |"]
    cats += [f"| {_w(c)} | {_w(d['predicted'])} | {d['confidence']:.2f}{gt(d)} |"
             for c, d in res["graphology_features"].items()]
    traits = [f"| Trait | Prediction | Probability | Method{gt_col} |", f"| --- | --- | --- | ---{gt_sep} |"]
    for t, d in res["personality_traits"].items():
        p, how = _trait_prob(d)
        traits.append(f"| {_w(t)} | {_w(d['predicted'])} | {p:.2f} | {how}{gt(d)} |")
    traits.append(f"\n<small>{RULES_NOTE}</small>")
    metrics = ["| Measurement | Value | Meaning |", "| --- | --- | --- |"]
    metrics += [f"| {k} | {res['metrics'][k]['value']} | {res['metrics'][k]['description']} |" for k in KEY_METRICS]
    return ("### Graphology categories\n" + head + "\n".join(cats), "\n".join(traits),
            "### Measurements\n" + "\n".join(metrics), res["disclaimer"])


def web(model_choice, port, server=False):
    """Browser UI. server=True is for hosting (e.g. the Cloudflare container): listen on all
    interfaces, no browser, models and the sample analyzed before the first visitor arrives."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    try:
        import gradio as gr
    except ImportError:
        sys.exit("The web demo needs gradio: pip install gradio")
    import hashlib
    import mimetypes
    from collections import OrderedDict
    mimetypes.add_type("image/webp", ".webp")       # slim Python images don't know it
    import demo_ui
    models, results = {}, OrderedDict()
    KEEP = 24                                        # cached analyses (the sample is never evicted)

    def go(image, which):
        if not image:
            raise gr.Error("Upload a handwriting image first.")
        key = (which, hashlib.md5(Path(image).read_bytes()).hexdigest())
        if key not in results:                       # re-opening the page doesn't re-analyze
            if which not in models:
                models[which] = load_models(which)
            results[key] = run(image, models[which], overlay_ext=".webp")
            while len(results) > KEEP:
                old = next(k for k in results if k[1] != sample_md5)
                del results[old]
        results.move_to_end(key)
        res, js, ov = results[key]
        cats, traits, metrics, disc = _md_tables(res)
        return (str(ov), demo_ui.trait_heatmap(res), cats, metrics, traits, disc, res, str(js))

    sample_md5 = hashlib.md5(SAMPLE.read_bytes()).hexdigest() if SAMPLE.exists() else None
    if server:
        print("Loading models and analyzing the sample page ...", flush=True)
        models[model_choice] = load_models(model_choice)
        if SAMPLE.exists():
            go(str(SAMPLE), model_choice)

    with gr.Blocks(title="Handwriting Analysis") as ui:
        gr.HTML(demo_ui.hero())
        with gr.Row():
            with gr.Column(scale=3, min_width=320):
                img = gr.Image(type="filepath", label="Handwriting page", height=380,
                               value=str(SAMPLE) if SAMPLE.exists() else None)
            with gr.Column(scale=2, min_width=280):
                which = gr.Dropdown(["auto", "features", "deep", "ensemble"], value=model_choice,
                                    label="Model")
                btn = gr.Button("Analyze", variant="primary")
                ex = example_pages()
                if ex:
                    gr.Examples(ex, inputs=img, label="Sample pages (writers the models never saw)")
        overlay = gr.Image(label="Measurement map", show_label=False, elem_classes="eth-overlay")
        heatmap = gr.HTML(demo_ui.EMPTY_HEATMAP, elem_classes="eth-section")
        with gr.Row():                               # columns stack on narrow screens
            with gr.Column(min_width=340):
                cats = gr.Markdown(elem_classes="eth-section")
            with gr.Column(min_width=340):
                metrics = gr.Markdown(elem_classes="eth-section")
        with gr.Accordion("Trait details as a table", open=False):
            traits = gr.Markdown(elem_classes="eth-section")
        with gr.Accordion("Full JSON", open=False):
            raw = gr.JSON()
            dl = gr.File(label="Download JSON")
        disc = gr.Markdown(elem_classes="eth-note")
        outputs = [overlay, heatmap, cats, metrics, traits, disc, raw, dl]
        btn.click(go, [img, which], outputs)
        if SAMPLE.exists():                          # show the sample's reading straight away
            ui.load(go, [img, which], outputs)
    if server:
        print(f"Serving on 0.0.0.0:{port}", flush=True)
    else:
        print("Opening the demo in your browser. Keep this window open; close it to stop the demo.")
    ui.launch(server_name="0.0.0.0" if server else None, server_port=port, inbrowser=not server,
              max_file_size="15mb", theme=demo_ui.theme(), css=demo_ui.CSS, head=demo_ui.HEAD)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="handwriting page image (default: a verification page)")
    ap.add_argument("--model", default="auto", choices=["auto", "features", "deep", "ensemble"])
    ap.add_argument("--dpi", type=float, help="scan resolution; enables x_height_mm")
    ap.add_argument("--web", action="store_true", help="launch the browser UI instead")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--server", action="store_true",
                    help="with --web: host mode (all interfaces, no browser, preload models)")
    a = ap.parse_args()
    if a.web:
        return web(a.model, a.port, server=a.server)
    image = a.image or str(SAMPLE)
    if not Path(image).exists():
        sys.exit(f"not found: {image}")
    res, js, ov = run(image, load_models(a.model), dpi=a.dpi)
    print(report(res))
    print(f"\nJSON:    {js}\nOverlay: {ov}")


if __name__ == "__main__":
    main()
