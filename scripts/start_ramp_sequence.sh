#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <start_phase> <start_checkpoint.pt>" >&2
  exit 1
fi

START_PHASE="$1"
START_CKPT="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export MORSE_AI_DATA="${MORSE_AI_DATA:-$HOME/morse-ai-data}"

cd "${REPO_DIR}"
source .venv/bin/activate

python model/run_ramp_sequence.py \
  --start-phase "${START_PHASE}" \
  --start-checkpoint "${START_CKPT}" \
  > "${MORSE_AI_DATA}/run_ramp_sequence.log" 2>&1
