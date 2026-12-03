#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p results activations_meanpool activations_meanpool_food101 activations_meanpool_eurosat
PY=python
HFCACHE=$HOME/.cache/huggingface
COMMON="HF_HOME=$HFCACHE HF_DATASETS_CACHE=$HFCACHE/datasets HF_HUB_OFFLINE=1"
declare -A MEM=(
  [clip_b16]=48G  [clip_l14]=64G  [clip_h14]=80G  [clip_g14]=96G  [clip_bigg14]=110G
  [dino_s]=32G    [dino_b]=48G    [dino_l]=64G    [dino_g]=110G
)
MODELS="clip_b16 clip_l14 clip_h14 clip_g14 clip_bigg14 dino_s dino_b dino_l dino_g"
submit_corpus () {
  local CORPUS="$1" EXTRA="${2:-}"
  for M in $MODELS; do
    sbatch --partition=gpu --gres=gpu:1 --time=08:00:00 --mem="${MEM[$M]}" \
      --job-name="mp_${CORPUS}_$M" --output="results/mp_${CORPUS}_${M}_%j.out" \
      --wrap="$COMMON MP_CORPUS=$CORPUS $EXTRA $PY extract_meanpool.py --config ../configs/config_real.yaml --key $M"
  done
}
echo "### ImageNet mean-pool (9) ###";  submit_corpus imagenet
echo "### Food-101 mean-pool (9) ###";  submit_corpus food101
if [ -n "${EUROSAT_DS_ID:-}" ]; then
  echo "### EuroSAT mean-pool (9), DS_ID=$EUROSAT_DS_ID ###"
  submit_corpus eurosat "DS_ID=$EUROSAT_DS_ID DS_SPLIT=${EUROSAT_DS_SPLIT:-train}"
else
  echo "### EuroSAT SKIPPED -- set EUROSAT_DS_ID=<hf id> and re-run to queue it ###"
fi
squeue -u "$USER"
echo "when all FINISH: bash submit_meanpool_analyze.sh"
