#!/bin/bash
# Job A launcher for this project - extract CLS activations for all 9 ViT rungs.
# Follows the cluster HPC setup: full project python environment, both HF cache
# vars, per-model --mem, one sbatch --wrap per model, %j logs.
#
#   bash submit_extract.sh          # submits 9 jobs; extras queue (PD) and auto-start
#
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p results activations

PY=python                       # project torch env
HFCACHE=$HOME/.cache/huggingface
COMMON="HF_HOME=$HFCACHE HF_DATASETS_CACHE=$HFCACHE/datasets HF_HUB_OFFLINE=1"

# per-model host RAM: <=600M->48G, ~1B->80-96G, ~1.8B->110G
declare -A MEM=(
  [clip_b16]=48G  [clip_l14]=64G  [clip_h14]=80G  [clip_g14]=96G  [clip_bigg14]=110G
  [dino_s]=32G    [dino_b]=48G    [dino_l]=64G    [dino_g]=110G
)

for M in clip_b16 clip_l14 clip_h14 clip_g14 clip_bigg14 dino_s dino_b dino_l dino_g; do
  sbatch --partition=gpu --gres=gpu:1 --time=08:00:00 --mem="${MEM[$M]}" \
    --job-name="xs_$M" --output="results/extract_${M}_%j.out" \
    --wrap="$COMMON $PY extract_real.py --config ../configs/config_real.yaml --key $M"
done

squeue -u "$USER"
