#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export MORSE_AI_DATA="${MORSE_AI_DATA:-$HOME/morse-ai-data}"

cd "${REPO_DIR}"
source .venv/bin/activate

python model/train.py \
  --manifest "${MORSE_AI_DATA}/manifests/synthetic_manifest.csv" \
  --epochs 100000 \
  --batch-size 64 \
  --lr 3e-4 \
  --warmup-steps 1000 \
  --grad-clip 5.0 \
  --weight-decay 1e-5 \
  --lr-decay-factor 0.5 \
  --lr-decay-patience 5 \
  --lr-min 1e-5 \
  --decode-check-clips 200 \
  --decode-check-threshold 0.5 \
  2>&1 | tee "${MORSE_AI_DATA}/train_clean_run.log"
