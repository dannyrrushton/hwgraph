#!/usr/bin/env bash
# One-time setup for the demo on macOS / Linux: creates .venv and installs everything into it.
# Needs Python 3.11-3.13 (https://www.python.org/downloads/) and an internet connection.
# Takes 5-10 minutes and about 2 GB of disk. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '\n==> %s\n' "$*"; }

# ---- find a suitable Python
PY=""
for c in python3.12 python3.13 python3.11 python3 python; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 14))' 2>/dev/null; then
        PY="$c"; break
    fi
done
if [ -z "$PY" ]; then
    echo "Python 3.11, 3.12 or 3.13 is needed but wasn't found."
    echo "Install Python 3.12 from https://www.python.org/downloads/ and run this again."
    exit 1
fi
say "Using $($PY --version) ($(command -v "$PY"))"

# ---- virtual environment
if [ ! -x .venv/bin/python ]; then
    say "Creating the environment in .venv"
    if ! "$PY" -m venv .venv; then
        echo "Couldn't create the environment. On Debian/Ubuntu run: sudo apt install python3-venv"
        exit 1
    fi
fi
VPY=.venv/bin/python
"$VPY" -m pip install --quiet --upgrade pip

# ---- packages (CPU-only PyTorch: much smaller download, and the demo doesn't need a GPU)
say "Installing PyTorch (CPU) - the largest download, please wait"
if [ "$(uname -s)" = "Darwin" ]; then
    "$VPY" -m pip install --quiet torch
else
    "$VPY" -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
fi
say "Installing the other packages"
"$VPY" -m pip install --quiet -r requirements-demo.txt

# ---- models
say "Checking the trained models"
"$VPY" fetch_models.py

say "Setup finished. Start the demo with:  bash start_demo.sh"
