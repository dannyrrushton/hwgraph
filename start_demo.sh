#!/usr/bin/env bash
# Start the handwriting demo (macOS / Linux). Runs setup the first time, then opens the browser.
#   bash start_demo.sh            browser demo
#   bash start_demo.sh --text     report in this window instead (analyzes demo01.png)
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "import gradio, torch, sklearn" 2>/dev/null; then
    echo "First run: setting things up (5-10 minutes, only needed once)."
    bash setup.sh
fi
if [ "${1:-}" = "--text" ]; then
    shift
    exec .venv/bin/python demo.py "$@"
fi
exec .venv/bin/python demo.py --web "$@"
