"""Generic corpus extractor (EuroSAT etc.) — source/output via env vars.
  SRC=parquet  PARQUET_GLOB=<glob>   # offline hub-dataset parquet (EuroSAT) -- RECOMMENDED
  SRC=dir      IMG_DIR=<folder>      # a local folder of RGB image files
  SRC=hf       DS_ID=<id>            # online/simple hub id (fails under HF_HUB_OFFLINE)
"""
import os
import numpy as np
import extract_real as E

_orig_cfg = E.load_cfg
_orig_iter = E.iter_images

OUT_DIR = os.environ.get("OUT_DIR", "activations_eurosat")
N_MATCH = int(os.environ.get("N_MATCH", "5000"))
N_SAE = int(os.environ.get("N_SAE", "20000"))


def _cfg(path):
    c = _orig_cfg(path)
    c["out_dir"] = OUT_DIR
    c["train_from_val"] = True
    c["n_match"] = N_MATCH
    c["n_sae_train"] = N_SAE
    return c


def _iter(cfg, split, n, smoke, offset=0):
    if smoke:
        yield from _orig_iter(cfg, split, n, True, offset)
        return
    src = os.environ.get("SRC", "parquet")
    if src == "dir":
        import glob
        from PIL import Image
        root = os.environ["IMG_DIR"]
        files = []
        for e in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp",
                  "*.JPG", "*.JPEG", "*.PNG"):
            files += glob.glob(os.path.join(root, "**", e), recursive=True)
        files = sorted(files)
        np.random.default_rng(cfg["seed"]).shuffle(files)
        for fp in files[offset:offset + n]:
            yield Image.open(fp)
    elif src == "parquet":
        import glob
        from datasets import load_dataset, Image as HFImage
        files = sorted(glob.glob(os.environ["PARQUET_GLOB"], recursive=True))
        if not files:
            raise FileNotFoundError("no parquet matched PARQUET_GLOB=" + os.environ.get("PARQUET_GLOB", ""))
        ds = load_dataset("parquet", data_files=files, split="train")
        col = "image" if "image" in ds.column_names else ds.column_names[0]
        if not isinstance(ds.features.get(col), HFImage):
            ds = ds.cast_column(col, HFImage())
        ds = ds.shuffle(seed=cfg["seed"]).select(range(offset, min(offset + n, len(ds))))
        for ex in ds:
            yield ex[col]
    else:
        from datasets import load_dataset
        ds = load_dataset(os.environ["DS_ID"], split=os.environ.get("DS_SPLIT", "train"))
        ds = ds.shuffle(seed=cfg["seed"]).select(range(offset, min(offset + n, len(ds))))
        col = "image" if "image" in ds.column_names else ds.column_names[0]
        for ex in ds:
            yield ex[col]


E.load_cfg = _cfg
E.iter_images = _iter

if __name__ == "__main__":
    E.main()
