#!/bin/bash
#SBATCH --job-name=crossfit
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=crossfit_%j.out
cd "$(dirname "$0")/../src"
PY=python
if [ -f cross_fit.py ]; then SDIR=.; elif [ -f cluster/cross_fit.py ]; then SDIR=cluster; else echo "ERROR: cross_fit.py not found"; exit 1; fi
$PY -c "import torch;print('cuda',torch.cuda.is_available())"
shopt -s nullglob
for d in activations activations_* cluster/activations cluster/activations_*; do
  [ -d "$d" ] || continue; case "$d" in *rand*) continue;; esac
  ls "$d"/acts_*.npz >/dev/null 2>&1 || continue
  base=$(basename "$d")
  case "$base" in activations) C=ImageNet;; *euro*) C=EuroSAT;; *food*) C=Food;; *) C="${base#activations_}";; esac
  echo "=== crossfit: $d -> $C ==="
  $PY "$SDIR/cross_fit.py" --acts-dir "$(cd "$d" && pwd)" --corpus "$C" --out "$(pwd)/results_crossfit" || echo "!! $C failed"
done
echo "DONE -> results_crossfit/"
