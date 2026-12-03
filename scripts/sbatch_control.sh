#!/bin/bash
#SBATCH --job-name=gauss_ctrl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=gauss_ctrl_%j.out

set -e
cd "$(dirname "$0")/../src"
PY=python

if [ -f analyze_real.py ]; then SDIR=.; elif [ -f cluster/analyze_real.py ]; then SDIR=cluster; else
  echo "ERROR: analyze_real.py not found in . or cluster/"; exit 1; fi
if [ -d activations_rand ]; then ADIR=activations; RDIR=activations_rand;
elif [ -d cluster/activations_rand ]; then ADIR=cluster/activations; RDIR=cluster/activations_rand;
else echo "ERROR: activations_rand/ not found -- run extract_randinit.py first"; exit 1; fi
echo "scripts in: $SDIR/   activations: $ADIR + $RDIR"

echo "host=$(hostname)  gpu=$CUDA_VISIBLE_DEVICES"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"

$PY "$SDIR/control_gauss_matched.py" \
    --acts-dir "$(cd "$ADIR" && pwd)" --rand-dir "$(cd "$RDIR" && pwd)" --rho 0.5 \
    --Ks 16,64,128,256 --tau 0.3 --width-mult 8 --sae-steps 1500 \
    --n-train 12000 --n-val 8000 --gauss-draws 3 \
    --out "$(pwd)/results_control"

echo "DONE -> results_control/control_gauss.csv"
