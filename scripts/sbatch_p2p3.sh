#!/bin/bash
#SBATCH --job-name=p2p3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=p2p3_%j.out
cd "$(dirname "$0")/../src"
PY=python
if [ -f positive_control.py ]; then SDIR=.; elif [ -f cluster/positive_control.py ]; then SDIR=cluster; else echo "ERROR: scripts not found"; exit 1; fi
$PY -c "import torch;print('cuda',torch.cuda.is_available())"
shopt -s nullglob
cof(){ case "$1" in activations) echo ImageNet;; *euro*) echo EuroSAT;; *food*) echo Food;; *) echo "${1#activations_}";; esac; }
run_all(){ for d in activations activations_* cluster/activations cluster/activations_*; do
  [ -d "$d" ] || continue; case "$d" in *rand*|*siglip*) continue;; esac
  ls "$d"/acts_*.npz >/dev/null 2>&1 || continue
  C=$(cof "$(basename "$d")"); AD="$(cd "$d" && pwd)"
  echo "=== $1 : $d -> $C ==="; $PY "$SDIR/$1" --acts-dir "$AD" --corpus "$C" --out "$(pwd)/$2" || echo "!! $1 $C failed"
done; }
echo "##### P2 positive control #####"; run_all positive_control.py results_poscontrol
echo "##### P3 threshold-free #####";   run_all threshold_free.py   results_thrfree
echo "DONE"
