#!/bin/bash
#SBATCH --job-name=overnight
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=overnight_%j.out
cd "$(dirname "$0")/../src"
PY=python
if [ -f cross_fit.py ]; then SDIR=.; elif [ -f cluster/cross_fit.py ]; then SDIR=cluster; else echo "ERROR: scripts not found"; exit 1; fi
$PY -c "import torch;print('cuda',torch.cuda.is_available())"
shopt -s nullglob
cof(){ case "$1" in activations) echo ImageNet;; *euro*) echo EuroSAT;; *food*) echo Food;; *) echo "${1#activations_}";; esac; }
run_all(){
  local script="$1" out="$2"
  for d in activations activations_* cluster/activations cluster/activations_*; do
    [ -d "$d" ] || continue; case "$d" in *rand*) continue;; esac
    ls "$d"/acts_*.npz >/dev/null 2>&1 || continue
    C=$(cof "$(basename "$d")"); AD="$(cd "$d" && pwd)"
    echo "=== $script : $d -> $C ==="
    $PY "$SDIR/$script" --acts-dir "$AD" --corpus "$C" --out "$(pwd)/$out" || echo "!! $script $C failed"
  done
}
echo "########## (1) CROSS-FIT (P0) ##########"; run_all cross_fit.py     results_crossfit
echo "########## (7) NOISE MANIPULATION ######"; run_all noise_manip.py    results_noise
echo "########## (5) TRAINING QUALITY ########"; run_all diag_quality.py   results_quality
echo "ALL DONE"
