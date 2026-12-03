"""Recover ImageNet-1k validation labels for the matched slice.

Used by the functional diagnostics (ablate_effect.py, class_enrich.py) that need
per-image class labels aligned to the val_match activation slice. Reads the same
validation parquet shards that extract_real.py uses (glob is relative to $HF_HOME).
"""
import os
import numpy as np


def recover_val_labels(cfg, n):
    import glob as _glob
    from datasets import load_dataset
    pat = cfg.get("val_parquet_glob")
    if not pat:
        raise FileNotFoundError("config has no val_parquet_glob; cannot recover labels")
    root = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    files = sorted(_glob.glob(os.path.join(root, pat)))
    if not files:
        raise FileNotFoundError(f"no val parquet matched {os.path.join(root, pat)}")
    ds = load_dataset("parquet", data_files=files, split="train")
    ds = ds.shuffle(seed=cfg["seed"]).select(range(0, n))   # offset 0 = val_match
    return np.asarray(ds["label"], dtype=np.int64)
