"""Make sure the trained models are present, then pre-load what the demo needs.

Run by setup.sh / setup.bat. A "Download ZIP" from GitHub, or a git clone without git-lfs, contains
small text pointers instead of the model files. This replaces each pointer with the real file from
GitHub and checks it against the SHA-256 in the pointer. It also caches the small DINOv2 config
from Hugging Face, so later runs of the demo don't need it.
"""
import hashlib
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "dannyrrushton/hwgraph"
MODELS = ["models/features_model.joblib", "models/deep/model.pt"]


def pointer(p: Path):
    """Return (sha256, size) if p is a Git LFS pointer file, else None."""
    if p.stat().st_size > 1024:
        return None
    lines = dict(l.split(" ", 1) for l in p.read_text(errors="ignore").splitlines() if " " in l)
    if not lines.get("version", "").startswith("https://git-lfs"):
        return None
    return lines["oid"].removeprefix("sha256:").strip(), int(lines["size"])


def ssl_context():
    # python.org installs on macOS ship without CA certificates; certifi comes with the demo deps
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download(rel: str, sha: str, size: int):
    url = f"https://media.githubusercontent.com/media/{REPO}/main/{rel}"
    dest, tmp = ROOT / rel, ROOT / (rel + ".part")
    print(f"  downloading {rel} ({size / 1e6:.0f} MB) ...", flush=True)
    h, done = hashlib.sha256(), 0
    with urllib.request.urlopen(url, context=ssl_context()) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk); h.update(chunk); done += len(chunk)
            print(f"\r  {done * 100 // size:3d}%", end="", flush=True)
    print()
    if h.hexdigest() != sha or done != size:
        tmp.unlink()
        sys.exit(f"  {rel}: download is corrupt (checksum mismatch). Run setup again.")
    shutil.move(tmp, dest)


def main():
    print("Checking models ...")
    for rel in MODELS:
        p = ROOT / rel
        if not p.exists():
            sys.exit(f"  {rel} is missing. Download the project again from GitHub.")
        ptr = pointer(p)
        if ptr:
            download(rel, *ptr)
        else:
            print(f"  {rel}: ok")

    print("Checking the deep model's backbone config (one-time download) ...")
    from transformers import AutoConfig
    AutoConfig.from_pretrained("facebook/dinov2-base")
    print("  ok")


if __name__ == "__main__":
    main()
