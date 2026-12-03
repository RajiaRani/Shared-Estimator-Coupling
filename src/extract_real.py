#!/usr/bin/env python
"""Job A - extract CLS activations from one ViT rung, at relative depths rho, on ImageNet-1k.

One sbatch-array task runs one model (selected by --index into config_real.yaml's `models`).
Writes activations/acts_<key>.npz with arrays  {split}_rho{rho}  (float16, shape [N, d]).

Backends:
  timm  -> CLIP + supervised ViTs; CLS = block[idx] output token 0 (via forward hook).
  hf    -> DINOv2; CLS = hidden_states[round(rho*L)] token 0 (output_hidden_states=True).

Preprocessing uses each model's OWN transform (CLIP-norm for CLIP, ImageNet-norm for
DINOv2) - the shared object across models is the IMAGE SET and its order, not the pixels.

SMOKE FIRST: `python extract_real.py --config config_real.yaml --index 0 --smoke`
runs 8 random images (no ImageNet, no download) to verify model loading + hooking + shapes
before you launch the real array. Do this once per backend (index 0 = timm, index 5 = hf).
"""
from __future__ import annotations
import argparse, os, sys

# Compute nodes on this cluster lack flock (NFS); make HuggingFace datasets use a soft
# file lock so load_dataset does not crash with "No locks available" on networked filesystems.
import filelock
filelock.FileLock = filelock.SoftFileLock

import numpy as np
import torch
import yaml


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def rho_block_idx(rho, depth):
    """Map rho in [0,1] to a 0-indexed transformer block/layer index."""
    return int(round(rho * (depth - 1)))


# --------------------------------------------------------------------------- #
def build_model(spec, device, dtype):
    """Return (backend, model, depth, preprocess-callable)."""
    backend, hf_id = spec["backend"], spec["id"]
    if backend == "timm":
        import timm
        m = timm.create_model(hf_id, pretrained=True, num_classes=0).eval().to(device, dtype)
        depth = len(m.blocks)
        cfg = timm.data.resolve_data_config({}, model=m)
        tfm = timm.data.create_transform(**cfg)              # PIL -> CHW tensor, model's own norm
        return backend, m, depth, (lambda pil: tfm(pil.convert("RGB")))
    elif backend == "hf":
        from transformers import AutoModel, AutoImageProcessor
        m = AutoModel.from_pretrained(hf_id).eval().to(device, dtype)
        depth = m.config.num_hidden_layers
        proc = AutoImageProcessor.from_pretrained(hf_id)
        def pp(pil):
            return proc(images=pil.convert("RGB"), return_tensors="pt")["pixel_values"][0]
        return backend, m, depth, pp
    raise ValueError(f"unknown backend {backend!r}")


@torch.no_grad()
def forward_cls(backend, model, batch, rhos, depth, device, dtype):
    """Return {rho: (B, d) CLS activations} for one image batch tensor (B,C,H,W)."""
    batch = batch.to(device, dtype)
    out = {}
    if backend == "timm":
        idxs = {r: rho_block_idx(r, depth) for r in rhos}
        caught = {}
        hooks = []
        for r, bi in idxs.items():
            def mk(rr):
                def hook(_m, _in, o):
                    t = o[0] if isinstance(o, (tuple, list)) else o     # (B, N+1, D)
                    caught[rr] = t[:, 0, :].float().cpu()               # CLS token
                return hook
            hooks.append(model.blocks[bi].register_forward_hook(mk(r)))
        model(batch)                                                    # triggers hooks
        for h in hooks:
            h.remove()
        out = {r: caught[r].numpy().astype(np.float16) for r in rhos}
    else:  # hf / dinov2
        o = model(pixel_values=batch, output_hidden_states=True)
        hs = o.hidden_states                                            # len = depth+1
        for r in rhos:
            li = int(round(r * depth))                                  # 0..depth
            out[r] = hs[li][:, 0, :].float().cpu().numpy().astype(np.float16)
    return out


# --------------------------------------------------------------------------- #
def iter_images(cfg, split, n, smoke, offset=0):
    """Yield PIL images (or dummy for smoke) for a split, up to n (starting at offset).

    split in {"val_match", "val_train"}  -> disjoint slices of the validation set
                                            (offline-safe; the robust default).
    split == "train"                     -> streamed slice of the train split
                                            (needs compute-node internet).
    """
    if smoke:
        from PIL import Image
        rng = np.random.default_rng(0)
        for _ in range(8):
            yield Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
        return
    from datasets import load_dataset
    if split.startswith("val"):
        # Load ONLY the pre-downloaded validation parquet shards (avoids the datasets
        # builder pulling all 294 train shards ~145GB). Falls back to the gated builder
        # only if no glob is configured.
        pat = cfg.get("val_parquet_glob")
        if pat:
            import glob as _glob
            from datasets import Image as HFImage
            root = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
            files = sorted(_glob.glob(os.path.join(root, pat)))
            if not files:
                raise FileNotFoundError(
                    f"no val parquet matched {os.path.join(root, pat)} -- run:\n"
                    "  hf download ILSVRC/imagenet-1k --repo-type dataset --include 'data/validation-*.parquet'")
            ds = load_dataset("parquet", data_files=files, split="train")
            if not isinstance(ds.features.get("image"), HFImage):
                ds = ds.cast_column("image", HFImage())   # decode bytes -> PIL
        else:
            ds = load_dataset(cfg["dataset"], split="validation")
        ds = ds.shuffle(seed=cfg["seed"]).select(range(offset, offset + n))
        for ex in ds:
            yield ex["image"]
    else:  # streamed train slice (avoids the 150GB full download; needs internet)
        ds = load_dataset(cfg["dataset"], split="train", streaming=True).shuffle(
            seed=cfg["seed"], buffer_size=10000)
        for i, ex in enumerate(ds):
            if i >= n:
                break
            yield ex["image"]


def extract_split(backend, model, depth, pp, cfg, split, n, rhos, device, dtype, smoke, offset=0):
    bs = int(cfg["batch"])
    buf, acc = [], {r: [] for r in rhos}
    def flush():
        if not buf:
            return
        batch = torch.stack(buf)
        res = forward_cls(backend, model, batch, rhos, depth, device, dtype)
        for r in rhos:
            acc[r].append(res[r])
        buf.clear()
    for k, pil in enumerate(iter_images(cfg, split, n, smoke, offset=offset)):
        buf.append(pp(pil))
        if len(buf) == bs:
            flush()
            if k % (bs * 20) == 0:
                print(f"  [{split}] {k+1} images", flush=True)
    flush()
    return {r: np.concatenate(acc[r], 0) for r in rhos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--index", type=int, default=None, help="row in config.models")
    ap.add_argument("--key", type=str, default=None, help="model key (overrides --index)")
    ap.add_argument("--smoke", action="store_true", help="8 random images, no ImageNet/download")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    models = cfg["models"]
    spec = next(m for m in models if m["key"] == args.key) if args.key else models[args.index]
    key = spec["key"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if (device == "cuda" and cfg.get("dtype") == "float16") else torch.float32
    print(f"== extract {key} ({spec['id']}) on {device}/{dtype} ==", flush=True)

    backend, model, depth, pp = build_model(spec, device, dtype)
    rhos = [float(r) for r in cfg["rhos"]]
    print(f"  depth={depth}  block idxs (timm)={ {r: rho_block_idx(r, depth) for r in rhos} }", flush=True)

    out = {}
    train_from_val = bool(cfg.get("train_from_val", True))
    n_match = 8 if args.smoke else int(cfg.get("n_match", 10000))
    n_sae = 8 if args.smoke else int(cfg.get("n_sae_train", cfg.get("n_train", 40000)))

    # matching + geometry set: a held-out slice of validation (offset 0)
    for r, a in extract_split(backend, model, depth, pp, cfg, "val_match", n_match,
                              rhos, device, dtype, args.smoke, offset=0).items():
        out[f"val_rho{r}"] = a

    # SAE-training set: disjoint val slice (offline) OR streamed train (needs internet)
    if train_from_val:
        for r, a in extract_split(backend, model, depth, pp, cfg, "val_train", n_sae,
                                  rhos, device, dtype, args.smoke, offset=n_match).items():
            out[f"train_rho{r}"] = a
    else:
        for r, a in extract_split(backend, model, depth, pp, cfg, "train", n_sae,
                                  rhos, device, dtype, args.smoke, offset=0).items():
            out[f"train_rho{r}"] = a

    d = out[f"val_rho{rhos[0]}"].shape[1]
    out_dir = cfg.get("out_dir", "activations")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"acts_{key}{'_smoke' if args.smoke else ''}.npz")
    np.savez_compressed(path, **out)
    print(f"OK  {key}: d={d}  saved {path}  arrays={list(out.keys())}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
