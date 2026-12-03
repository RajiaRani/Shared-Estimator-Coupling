#!/bin/bash
# ONE-TIME, LOGIN NODE (needs internet). ~12 GB. Forces ONLINE regardless of your shell's offline export.
set -euo pipefail
export HF_HOME=$HOME/.cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
PY=python
$PY -c "from datasets import load_dataset; d=load_dataset('NeelNanda/pile-10k', split='train'); print('pile-10k rows', len(d))"
$PY - <<'PYEOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
for mm in ["pythia-70m","pythia-160m","pythia-410m","pythia-1b","pythia-1.4b","pythia-2.8b"]:
    print("downloading", mm, flush=True); AutoModelForCausalLM.from_pretrained("EleutherAI/"+mm)
print("ALL PYTHIA MODELS CACHED")
PYEOF
echo "DONE -> bash submit_llm.sh"
