# Shared-Estimator Coupling Can Inflate Reproducibility-Transfer Associations in Sparse Autoencoders

<p align="center"><img src="assets/fig1.png" width="100%"></p>

<p align="center"><b>Figure 1.</b> One shared estimator reads both reproducibility and transfer.</p>

Official code for our AAAI-27 Main Technical Track paper. The paper shows that using **one shared correlation
estimator** to measure both SAE **reproducibility** (across seeds) and cross-model
**transfer** (across scale) can *couple* the two measurements and inflate their
association — so same-estimator evidence alone cannot establish a real
reproducibility→transfer link. We back this with a planted-correspondence benchmark,
a no-learning (random-init) control, a feature non-identifiability analysis, a null
simulation, and a language-model replication on a Pythia ladder.

## Install

```bash
pip install -r requirements.txt
```

Python 3.10+. A GPU is recommended for extraction and SAE training but not required for
the CPU aggregation/statistics steps.

## Data (downloaded separately — nothing is shipped here)

No activations, datasets, or model weights are included (they are large and regenerated
by the pipeline). You provide them once:

| Asset | Source | Used by |
|---|---|---|
| ImageNet-1k **validation** parquet shards | `hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/validation-*.parquet"` | `extract_real.py` (via `val_parquet_glob` in `configs/config_real.yaml`) |
| Food-101 | HuggingFace `datasets` | `extract_food101.py` |
| EuroSAT (parquet) | HuggingFace `datasets` | `extract_generic.py` (`SRC=parquet PARQUET_GLOB=...`) |
| Pile-10k | HuggingFace `NeelNanda/pile-10k` | `extract_llm.py` (language replication) |
| OpenCLIP + DINOv2 + Pythia weights | HuggingFace hub (auto-cached in `$HF_HOME`) | extraction |

Model ladders (see `configs/config_real.yaml`): **OpenCLIP** `B/16, L/14, H/14, g/14, bigG/14`
and **DINOv2** `S, B, L, g` (9 vision rungs); **Pythia** `70m … 2.8b` for the language replication.

## Layout

```
configs/   config_real.yaml         # the 9-model ViT extraction config
src/        *.py                    # all Python (flat: imports resolve as siblings)
scripts/    *.sh                    # sanitized SLURM launchers (reference only)
```

## How to run

The Python modules import each other as flat siblings, so run them from inside `src/`:

```bash
cd src

# 1. Extract CLS activations for one model (smoke = 8 random images, no download)
python extract_real.py --config ../configs/config_real.yaml --key clip_b16 --smoke
#    ... repeat per model (--key clip_l14, ..., dino_g) to build activations/acts_<key>.npz

# 2. Main dissociation: seed-floor vs transfer, activation vs weight space
python analyze_real.py --acts-dir activations --rho 0.5 --K 64 --seeds 5 --sae-steps 2000

# 3. Pool per-corpus CSVs and run dependence-aware inference (CPU)
python corr_pool.py --dir ../results
python gauntlet.py --dir ../results
python gauntlet_stats.py --dir ../results
```

The `scripts/*.sh` files are the SLURM array launchers used to run the full sweep on a
cluster; they are kept as a reference for the exact per-model memory/partition settings.
They are **not** required to reproduce the results — the commands above do.

## Script → paper result map

| Paper result | Producer script(s) | Aggregator |
|---|---|---|
| **Headline dissociation** — activation seed-floor tracks transfer; weight-space diagnostics do not | `independent_estimators.py`, `indep_containment.py`, `seed_all.py`, `seed_decoder.py`, `seedfloor_all.py`, `transfer_matrix.py`, `threshold_free.py` | `corr_pool.py`, `gauntlet.py`, `gauntlet_stats.py` (pooled n=21) |
| **Planted-correspondence benchmark** | `planted_sae.py`, `planted_constructions.py`, `split_merge_v2.py`, `positive_control.py` | — |
| **No-learning (random-init) control** | `extract_randinit.py`, `changed_conclusion.py`, `control_gauss_matched.py`, `pr_matched_gauss.py` | — |
| **Feature non-identifiability across seeds** | `seed_detail.py`, `seedfloor_all.py`, `seed_decoder.py` | `diag_quality.py` |
| **Null: shared estimator non-diagnostic** | `injection_realdata.py`, `noise_manip.py`, `cross_fit.py` | `gauntlet_stats.py` |
| **Language replication (Pythia ladder)** | `extract_llm.py`, `llm_analyze.py` | (writes `llm_coupling.csv`) |
| **Robustness / mechanism / deconfounding** | `robustness_deconfound.py`, `rank_all.py`, `ev_all.py`, `analyze_effrank_calibcka.py`, `analyze_relu.py`, `analyze_strict.py`, `class_enrich.py`, `ablate_effect.py` | `analyze_robust.py` |
| **Second readout site / corpora robustness** | `extract_meanpool.py`, `extract_food101.py`, `extract_generic.py` | — |

Shared library modules used across the above: `analyze_real.py` (SAE, matchers, transfer,
geometry), `analyze_stats.py` (matched-fraction stats), `repro_firing.py` (firing-set
agreement), `labels.py` (validation-label recovery for the functional diagnostics).
