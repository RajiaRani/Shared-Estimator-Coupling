#!/usr/bin/env python3
"""Seed floor (reproducibility) per model, configurable --seeds and --models.
Reuses analyze_real.py's functions so numbers match the paper. Reads cached acts only."""
import os, csv, argparse
import numpy as np, torch
from analyze_real import CLIP, DINO, load_split, train_sae, encode_sae, transfer_T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", default="")
    ap.add_argument("--out", default="results_seeds_all")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    requested = [m for m in a.models.split(",") if m] or (CLIP + DINO)
    keys = [k for k in requested if os.path.exists(os.path.join(a.acts_dir, f"acts_{k}.npz"))]
    print(f"models: {keys} | dev={dev} rho={a.rho} K={a.K} tau={a.tau} seeds={a.seeds}", flush=True)

    rows = []
    for k in keys:
        vH, tH = load_split(a.acts_dir, k, a.rho)
        codes = []
        for s in range(a.seeds):
            sae, stats = train_sae(tH, a.width_mult * a.K, a.K, a.sae_steps, a.lr, s, dev)
            codes.append(encode_sae(sae, stats, vH, dev))
        pairs = [transfer_T(codes[i], codes[j], a.K, a.tau, rng)[0]
                 for i in range(len(codes)) for j in range(i + 1, len(codes))]
        t_seed, t_std = float(np.mean(pairs)), float(np.std(pairs))
        rows.append({"model": k, "seeds": a.seeds, "T_seed": round(t_seed, 4),
                     "T_seed_std": round(t_std, 4), "n_pairs": len(pairs)})
        print(f"  {k:14s} T_seed={t_seed:.4f}  std={t_std:.4f}  ({len(pairs)} pairs)", flush=True)

    tag = "_".join(keys) if keys else "none"
    out_csv = os.path.join(a.out, f"seedfloor_{tag}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "seeds", "T_seed", "T_seed_std", "n_pairs"])
        w.writeheader(); w.writerows(rows)
    print(f"OK  wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
