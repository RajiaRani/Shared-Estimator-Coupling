#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p results results_llm activations_llm
PY=python
HFCACHE=$HOME/.cache/huggingface
COMMON="HF_HOME=$HFCACHE HF_DATASETS_CACHE=$HFCACHE/datasets HF_HUB_OFFLINE=1"
declare -A MEM=([pythia_70m]=32G [pythia_160m]=32G [pythia_410m]=48G [pythia_1b]=64G [pythia_1p4b]=80G [pythia_2p8b]=110G)
MODELS="pythia_70m pythia_160m pythia_410m pythia_1b pythia_1p4b pythia_2p8b"
ids=""
for M in $MODELS; do
  jid=$(sbatch --parsable --partition=gpu --gres=gpu:1 --time=04:00:00 --mem="${MEM[$M]}" \
    --job-name="llm_$M" --output="results/llm_extract_${M}_%j.out" \
    --wrap="$COMMON $PY extract_llm.py --key $M --out-dir $(pwd)/activations_llm")
  ids="${ids}:${jid}"; echo "submitted $M -> $jid"
done
sbatch --partition=gpu --gres=gpu:1 --time=03:00:00 --mem=64G --dependency=afterok${ids} \
  --job-name=llm_an --output=results/llm_analyze_%j.out \
  --wrap="$COMMON $PY llm_analyze.py --acts-dir $(pwd)/activations_llm --K 64 --seeds 5 --sae-steps 2000 --out $(pwd)/results_llm"
echo "analysis queued (afterok${ids})"; squeue -u "$USER" | grep llm_ || true
