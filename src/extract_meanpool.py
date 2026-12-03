#!/usr/bin/env python
"""SECOND READOUT SITE (answers Reviewer 1: "only ViT CLS-token SAEs").
Mean-pools the token sequence instead of taking CLS (token 0). Only functional change vs
extract_real.py; same models/images/depths/array-names -> downstream analysis unchanged.
Corpus chosen by MP_CORPUS env (imagenet|food101|eurosat). Writes to *_meanpool dirs.
"""
import os
import numpy as np
import torch
import extract_real as E

CORPUS = os.environ.get("MP_CORPUS", "imagenet").lower()
_orig_iter = E.iter_images
_orig_cfg = E.load_cfg


@torch.no_grad()
def forward_pool(backend, model, batch, rhos, depth, device, dtype):
    """Return {rho: (B, d)} = MEAN over the token sequence (not CLS)."""
    batch = batch.to(device, dtype)
    out = {}
    if backend == "timm":
        idxs = {r: E.rho_block_idx(r, depth) for r in rhos}
        caught, hooks = {}, []
        for r, bi in idxs.items():
            def mk(rr):
                def hook(_m, _in, o):
                    t = o[0] if isinstance(o, (tuple, list)) else o     # (B, N+1, D)
                    caught[rr] = t.mean(dim=1).float().cpu()            # MEAN (was t[:, 0, :])
                return hook
            hooks.append(model.blocks[bi].register_forward_hook(mk(r)))
        model(batch)
        for h in hooks:
            h.remove()
        out = {r: caught[r].numpy().astype(np.float16) for r in rhos}
    else:  # hf / dinov2
        o = model(pixel_values=batch, output_hidden_states=True)
        hs = o.hidden_states
        for r in rhos:
            li = int(round(r * depth))
            out[r] = hs[li].mean(dim=1).float().cpu().numpy().astype(np.float16)  # MEAN (was [:, 0, :])
    return out


E.forward_cls = forward_pool


def _cfg(path):
    c = _orig_cfg(path)
    if CORPUS == "imagenet":
        c["out_dir"] = "activations_meanpool"
    elif CORPUS == "food101":
        c["out_dir"] = "activations_meanpool_food101"
        c["train_from_val"] = False
    elif CORPUS == "eurosat":
        c["out_dir"] = os.environ.get("OUT_DIR", "activations_meanpool_eurosat")
        c["train_from_val"] = True
        c["n_match"] = int(os.environ.get("N_MATCH", "5000"))
        c["n_sae_train"] = int(os.environ.get("N_SAE", "20000"))
    else:
        raise ValueError(f"MP_CORPUS must be imagenet|food101|eurosat, got {CORPUS!r}")
    return c


def _img_of(ex):
    for k in ("image", "img", "jpg", "picture", "pixel_values"):
        if k in ex:
            return ex[k]
    raise KeyError(f"no image column in {list(ex.keys())}")


def _iter(cfg, split, n, smoke, offset=0):
    if smoke:
        yield from _orig_iter(cfg, split, n, True, offset)
        return
    if CORPUS == "imagenet":
        yield from _orig_iter(cfg, split, n, False, offset)
        return
    from datasets import load_dataset
    if CORPUS == "food101":
        hfsplit = "train" if split == "train" else "validation"
        try:
            ds = load_dataset("food101", split=hfsplit)
        except Exception:
            ds = load_dataset("food101", split=hfsplit, trust_remote_code=True)
        ds = ds.shuffle(seed=cfg["seed"]).select(range(offset, offset + n))
        for ex in ds:
            yield ex["image"]
    else:  # eurosat: one shuffled source, disjoint offset slices
        ds_id = os.environ["DS_ID"]
        sp = os.environ.get("DS_SPLIT", "train")
        try:
            ds = load_dataset(ds_id, split=sp)
        except Exception:
            ds = load_dataset(ds_id, split=sp, trust_remote_code=True)
        ds = ds.shuffle(seed=cfg["seed"]).select(range(offset, min(offset + n, len(ds))))
        for ex in ds:
            yield _img_of(ex)


E.load_cfg = _cfg
E.iter_images = _iter

if __name__ == "__main__":
    E.main()
