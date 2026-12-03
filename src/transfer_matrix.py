#!/usr/bin/env python3
"""Transfer detail: pairwise cross-MODEL feature correspondence (learning view).
Trains one SAE (seed 0) per model, then the pairwise transfer matrix (normalized T)."""
import os, csv, argparse, itertools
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
    ap.add_argument("--models", default="")
    ap.add_argument("--out", default="results_transfer_detail")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    req = [m for m in a.models.split(",") if m] or (CLIP + DINO)
    keys = [k for k in req if os.path.exists(os.path.join(a.acts_dir, f"acts_{k}.npz"))]
    print(f"models={keys} dev={dev} rho={a.rho} K={a.K} tau={a.tau}", flush=True)

    codes = {}
    for k in keys:
        vH, tH = load_split(a.acts_dir, k, a.rho)
        sae, stats = train_sae(tH, a.width_mult * a.K, a.K, a.sae_steps, a.lr, 0, dev)
        codes[k] = encode_sae(sae, stats, vH, dev)
        print(f"  trained SAE on {k}", flush=True)

    n = len(keys)
    M = np.eye(n)
    for i, j in itertools.combinations(range(n), 2):
        M[i, j] = M[j, i] = transfer_T(codes[keys[i]], codes[keys[j]], a.K, a.tau, rng)[0]

    print(f"\n=== pairwise TRANSFER matrix (model vs model, K={a.K}) ===", flush=True)
    print("          " + " ".join(f"{k[:9]:>9s}" for k in keys), flush=True)
    for i, k in enumerate(keys):
        print(f"{k[:9]:>9s} " + " ".join(f"{M[i,j]:9.2f}" for j in range(n)), flush=True)

    rows = [{"A": keys[i], "B": keys[j], "T": round(float(M[i, j]), 4)}
            for i in range(n) for j in range(n) if i != j]
    with open(os.path.join(a.out, "transfer_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["A", "B", "T"]); w.writeheader(); w.writerows(rows)
    print(f"\nOK wrote {a.out}/transfer_matrix.csv", flush=True)


if __name__ == "__main__":
    main()
