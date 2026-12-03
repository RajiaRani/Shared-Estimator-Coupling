#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p results results_q7 results_q2
PY=python
HFCACHE=$HOME/.cache/huggingface
COMMON="HF_HOME=$HFCACHE HF_HUB_OFFLINE=1"
[ -d activations_rand ] || echo "WARNING: activations_rand/ not found -> Q7 no-learning-null column will be blank."
sbatch --partition=gpu --gres=gpu:1 --time=05:00:00 --mem=64G --job-name=q7 --output=results/q7_%j.out \
  --wrap="$COMMON $PY changed_conclusion.py --trained-dir $(pwd)/activations --rand-dir $(pwd)/activations_rand --corpus ImageNet --K 64 --sae-steps 2000 --out $(pwd)/results_q7"
sbatch --partition=gpu --gres=gpu:1 --time=05:00:00 --mem=64G --job-name=q2 --output=results/q2_%j.out \
  --wrap="$COMMON $PY planted_constructions.py --acts-dir $(pwd)/activations --model clip_l14 --K 64 --sae-steps 2000 --reps 3 --out $(pwd)/results_q2"
squeue -u "$USER" | grep -E 'q7|q2' || true
echo "when done:  tail -20 results/q7_*.out ; tail -25 results/q2_*.out"
