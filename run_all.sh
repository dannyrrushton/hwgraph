#!/usr/bin/env bash
# Full pipeline: data -> features -> both models -> verification on the held-out 5%.
set -euo pipefail
cd "$(dirname "$0")"
WORKERS=${WORKERS:-$(( $(nproc) - 1 ))}

python prepare_data.py --workers 8                 # ~5 GB download from Hugging Face
python extract_features.py --workers "$WORKERS"    # CPU
python train_features.py                           # CPU, ~1-2 min
python train_deep.py "$@"                          # GPU; extra args pass through
python verify.py --model ensemble                  # 5% verification split
echo
echo "Analyze one verification image:"
echo "  python analyze.py data/pages/\$(awk -F, '\$4==\"verification\"{print \$3; exit}' data/split.csv)"
