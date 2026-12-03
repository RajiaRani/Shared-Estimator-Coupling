#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p results results_meanpool
PY=python
HFCACHE=$HOME/.cache/huggingface
COMMON="HF_HOME=$HFCACHE HF_DATASETS_CACHE=$HFCACHE/datasets HF_HUB_OFFLINE=1"
label_of () {
  case "$1" in
    activations_meanpool) echo ImageNet;;
    *euro*) echo EuroSAT;;
    *food*) echo Food;;
    *) echo "${1#activations_meanpool_}";;
  esac
}
shopt -s nullglob
n=0
for d in activations_meanpool activations_meanpool_*; do
  [ -d "$d" ] || continue
  ls "$d"/acts_*.npz >/dev/null 2>&1 || { echo "skip $d (no acts_*.npz yet)"; continue; }
  C=$(label_of "$d"); AD="$(cd "$d" && pwd)"; n=$((n+1))
  echo "=== queue analysis: $d -> corpus=$C ==="
  sbatch --partition=gpu --gres=gpu:1 --time=05:00:00 --mem=64G \
    --job-name="mpan_$C" --output="results/mpanalyze_${C}_%j.out" \
    --wrap="$COMMON $PY indep_containment.py --acts-dir '$AD' --corpus '$C' --K 64 --seeds 5 --sae-steps 2000 --out '$(pwd)/results_meanpool'"
done
echo "queued $n analysis job(s)"; squeue -u "$USER"
echo "when all FINISH: python corr_pool.py"
