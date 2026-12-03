#!/bin/bash
# Jobs B-F: run the real-data cross-scale dissociation analysis on the 9 extracted .npz.
# Reads only activations/*.npz (no HuggingFace / no network). One GPU speeds SAE training.
#   bash submit_analyze.sh
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p results
PY=python
sbatch --partition=gpu --gres=gpu:1 --time=03:00:00 --mem=64G --job-name=analyze35 \
  --output=results/analyze_%j.out \
  --wrap="$PY analyze_real.py --acts-dir activations --rho 0.5 --K 64 --seeds 5 --sae-steps 2000"