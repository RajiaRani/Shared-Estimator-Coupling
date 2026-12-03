#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p results results_planted results_ablate
PY=python
HFCACHE=$HOME/.cache/huggingface
COMMON="HF_HOME=$HFCACHE HF_DATASETS_CACHE=$HFCACHE/datasets HF_HUB_OFFLINE=1"

sbatch --partition=gpu --gres=gpu:1 --time=06:00:00 --mem=64G \
  --job-name=planted --output=results/planted_%j.out \
  --wrap="$COMMON $PY planted_sae.py --acts-dir $(pwd)/activations --model clip_l14 \
          --K 64 --seeds 5 --sae-steps 2000 --reps 3 --out $(pwd)/results_planted"

sbatch --partition=gpu --gres=gpu:1 --time=06:00:00 --mem=96G \
  --job-name=ablate --output=results/ablate_%j.out \
  --wrap="$COMMON $PY ablate_effect.py --acts-dir $(pwd)/activations --corpus ImageNet \
          --config ../configs/config_real.yaml --K 64 --seeds 5 --sae-steps 2000 --out $(pwd)/results_ablate"

squeue -u "$USER" | grep -E 'planted|ablate' || true
echo
echo "when both FINISH:"
echo "  tail -40 results/planted_*.out"
echo "  tail -20 results/ablate_*.out"
