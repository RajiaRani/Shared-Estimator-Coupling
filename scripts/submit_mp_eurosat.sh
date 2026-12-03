#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p results activations_meanpool_eurosat
PY=python
HFCACHE=$HOME/.cache/huggingface
COMMON="HF_HOME=$HFCACHE HF_DATASETS_CACHE=$HFCACHE/datasets HF_HUB_OFFLINE=1"
DS_ID="${EUROSAT_DS_ID:-blanchon/EuroSAT_RGB}"; DS_SPLIT="${EUROSAT_DS_SPLIT:-train}"
declare -A MEM=(
  [clip_b16]=48G  [clip_l14]=64G  [clip_h14]=80G  [clip_g14]=96G  [clip_bigg14]=110G
  [dino_s]=32G    [dino_b]=48G    [dino_l]=64G    [dino_g]=110G
)
for M in clip_b16 clip_l14 clip_h14 clip_g14 clip_bigg14 dino_s dino_b dino_l dino_g; do
  sbatch --partition=gpu --gres=gpu:1 --time=08:00:00 --mem="${MEM[$M]}" \
    --job-name="mp_eurosat_$M" --output="results/mp_eurosat_${M}_%j.out" \
    --wrap="$COMMON MP_CORPUS=eurosat DS_ID=$DS_ID DS_SPLIT=$DS_SPLIT $PY extract_meanpool.py --config ../configs/config_real.yaml --key $M"
done
squeue -u "$USER" | grep mp_eurosat
