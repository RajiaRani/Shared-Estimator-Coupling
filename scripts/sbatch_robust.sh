#!/bin/bash
#SBATCH --job-name=robust
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=robust_%j.out
set -e
cd "$(dirname "$0")/../src"
PY=python
if [ -f robustness_deconfound.py ]; then SDIR=.; elif [ -f cluster/robustness_deconfound.py ]; then SDIR=cluster; else
  echo "ERROR: robustness_deconfound.py not found"; exit 1; fi
echo "script dir: $SDIR"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
shopt -s nullglob
for d in activations activations_* cluster/activations cluster/activations_*; do
  [ -d "$d" ] || continue
  case "$d" in *rand*) continue;; esac
  ls "$d"/acts_*.npz >/dev/null 2>&1 || continue
  base=$(basename "$d")
  case "$base" in
    activations) C=ImageNet;;
    *euro*) C=EuroSAT;;
    *food*) C=Food;;
    *) C="${base#activations_}";;
  esac
  echo "=== $d  ->  corpus=$C ==="
  $PY "$SDIR/robustness_deconfound.py" --acts-dir "$(cd "$d" && pwd)" --corpus "$C" \
      --Ks 16,64,128,256 --taus 0.3,0.4,0.5,0.6,0.7 --seeds 5 --sae-steps 2000 \
      --n-train 12000 --n-val 8000 --out "$(pwd)/results_robust"
done
echo "DONE -> results_robust/robust_*.csv"
