"""Second-corpus (Food-101) extraction for cross-dataset robustness (reviewer Q8)."""
import extract_real as E

_orig_cfg = E.load_cfg
_orig_iter = E.iter_images


def _cfg(path):
    c = _orig_cfg(path)
    c["out_dir"] = "activations_food101"
    c["train_from_val"] = False
    return c


def _iter_food101(cfg, split, n, smoke, offset=0):
    if smoke:
        yield from _orig_iter(cfg, split, n, True, offset)
        return
    from datasets import load_dataset
    hfsplit = "train" if split == "train" else "validation"
    try:
        ds = load_dataset("food101", split=hfsplit)
    except Exception:
        ds = load_dataset("food101", split=hfsplit, trust_remote_code=True)
    ds = ds.shuffle(seed=cfg["seed"]).select(range(offset, offset + n))
    for ex in ds:
        yield ex["image"]


E.load_cfg = _cfg
E.iter_images = _iter_food101

if __name__ == "__main__":
    E.main()
