#!/bin/bash
#SBATCH --job-name=strengthen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=strengthen_%j.out
cd "$(dirname "$0")/../src"
PY=python
if [ -f independent_estimators.py ]; then SDIR=.; elif [ -f cluster/independent_estimators.py ]; then SDIR=cluster; else
  echo "ERROR: scripts not found"; exit 1; fi
echo "script dir: $SDIR"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
shopt -s nullglob
IMAGENET_DIR=""
corpus_of () { case "$1" in activations) echo ImageNet;; *euro*) echo EuroSAT;; *food*) echo Food;; *) echo "${1#activations_}";; esac; }
echo "########## (1) independent estimators ##########"
for d in activations activations_* cluster/activations cluster/activations_*; do
  [ -d "$d" ] || continue; case "$d" in *rand*) continue;; esac
  ls "$d"/acts_*.npz >/dev/null 2>&1 || continue
  C=$(corpus_of "$(basename "$d")"); AD="$(cd "$d" && pwd)"
  [ "$C" = "ImageNet" ] && IMAGENET_DIR="$AD"
  echo "=== indep: $d -> $C ==="
  $PY "$SDIR/independent_estimators.py" --acts-dir "$AD" --corpus "$C" --K 64 --seeds 5 --sae-steps 2000 --out "$(pwd)/results_indep" || echo "!! indep $C failed"
done
echo "########## (2) depth robustness at rho=0.75 ##########"
for d in activations activations_* cluster/activations cluster/activations_*; do
  [ -d "$d" ] || continue; case "$d" in *rand*) continue;; esac
  ls "$d"/acts_*.npz >/dev/null 2>&1 || continue
  C=$(corpus_of "$(basename "$d")"); AD="$(cd "$d" && pwd)"
  echo "=== rho0.75: $d -> $C ==="
  $PY "$SDIR/robustness_deconfound.py" --acts-dir "$AD" --corpus "$C" --rho 0.75 --Ks 16,64,128,256 --taus 0.3,0.4,0.5,0.6,0.7 --seeds 5 --sae-steps 2000 --out "$(pwd)/results_robust_rho75" || echo "!! rho75 $C failed (maybe no val_rho0.75 key)"
done
echo "########## (3) real-activation injection (ImageNet) ##########"
if [ -n "$IMAGENET_DIR" ]; then
  for m in clip_l14 clip_g14 dino_b; do
    echo "=== inject: $m ==="
    $PY "$SDIR/injection_realdata.py" --acts-dir "$IMAGENET_DIR" --model "$m" --K 40 --N 1500 --M 80 --out "$(pwd)/results_inject" || echo "!! inject $m failed"
  done
else echo "no ImageNet dir found for injection"; fi
echo "ALL DONE -> results_indep/ results_robust_rho75/ results_inject/"
