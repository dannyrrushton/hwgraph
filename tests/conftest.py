"""Prints the verification results at the end of the pytest run (pytest hides test stdout).

    HWGRAPH_SHOW=3 pytest tests/      # also print the full JSON for the first 3 pages (default 0)
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "test_verification_report.json"
JSON_DIR = ROOT / "results" / "verification"


def pytest_sessionstart(session):
    REPORT.unlink(missing_ok=True)  # never print a stale report from an earlier run


def _fmt(v, w=7):
    return f"{v:{w}.3f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"


def pytest_terminal_summary(terminalreporter):
    tr = terminalreporter
    if not REPORT.exists():
        tr.write_sep("=", "verification results")
        tr.write_line("No results: the model tests were skipped. Reasons are listed under 'short test summary'.")
        tr.write_line("Usually: no trained model in models/ (run train_features.py / train_deep.py),")
        tr.write_line("or data/pages/ missing (run prepare_data.py).")
        return
    rep = json.loads(REPORT.read_text())
    tr.write_sep("=", f"verification results: {rep['n_pages']} pages, unseen writers, models={rep['models']}")
    hdr = f"{'label':24s} {'acc':>7s} {'majority':>8s} {'bal_acc':>7s} {'chance':>7s}  class counts"
    for group in ("categories", "traits"):
        tr.write_line("")
        tr.write_line(f"{group.upper()}", bold=True)
        tr.write_line(hdr)
        for name, s in rep[group].items():
            line = (f"{name:24s} {_fmt(s['accuracy'])} {_fmt(s['majority_baseline_accuracy'], 8)} "
                    f"{_fmt(s['balanced_accuracy'])} {_fmt(s['chance_balanced_accuracy'])}  {s['class_counts']}")
            if not s["evaluable"]:
                line += "  (too few examples to score)"
            tr.write_line(line)

    files = sorted(JSON_DIR.glob("*.json"))
    if files:
        ex = json.loads(files[0].read_text())
        tr.write_line("")
        tr.write_sep("-", f"example analysis: {ex['image_id']} (writer {ex['dataset_record']['writer_id']}, "
                          f"{ex['dataset_record']['categories_correct']} categories, "
                          f"{ex['dataset_record']['traits_correct']} traits correct)")
        m = ex["metrics"]
        keys = ["slant_deg", "x_height_px", "word_spacing", "line_spacing", "baseline_waviness",
                "size_variability", "ink_raw_mean", "margin_left", "n_lines", "n_words"]
        tr.write_line("metrics:  " + ", ".join(f"{k}={m[k]['value']}" for k in keys))
        tr.write_line(f"{'category':16s} {'predicted':34s} {'actual':34s} conf")
        for c, v in ex["graphology_features"].items():
            mark = "ok " if v.get("correct") else "X  "
            tr.write_line(f"{mark}{c:13s} {v['predicted']:34s} {v.get('actual', '-'):34s} {v['confidence']}")
        tr.write_line(f"{'trait':24s} {'predicted':18s} {'actual':18s} method")
        for t, v in ex["personality_traits"].items():
            mark = "ok " if v.get("correct") else "X  "
            tr.write_line(f"{mark}{t:21s} {v['predicted']:18s} {v.get('actual', '-'):18s} {v['method']}")
        n_show = int(os.environ.get("HWGRAPH_SHOW", "0"))
        for f in files[:n_show]:
            tr.write_sep("-", f"full JSON: {f.name}")
            tr.write_line(f.read_text())
        tr.write_line("")
        tr.write_line(f"per-page JSON: {JSON_DIR}/  ({len(files)} files)")
    tr.write_line(f"scores:        {REPORT}")
