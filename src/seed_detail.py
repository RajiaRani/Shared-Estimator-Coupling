#!/usr/bin/env python3
"""Per-seed / per-K reproducibility detail for ONE model (learning view).
For each K: train --seeds SAEs, print the full pairwise seed-agreement matrix
(normalized T: 0 random floor, 1 self), per-seed averages, and the overall T_seed."""
import os, csv, argparse, itertools
import numpy as np, torch
from analyze_real import load_split, train_sae, encode_sae, transfer_T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--model", default="clip_l14")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--klist", default="16,64,128,256,512")
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="results_seed_detail")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    Ks = [int(x) for x in a.klist.split(",") if x]
    vH, tH = load_split(a.acts_dir, a.model, a.rho)
    print(f"model={a.model} dev={dev} rho={a.rho} seeds={a.seeds} Ks={Ks}", flush=True)

    rows = []
    for K in Ks:
        codes = []
        for s in range(a.seeds):
            sae, stats = train_sae(tH, a.width_mult * K, K, a.sae_steps, a.lr, s, dev)
            codes.append(encode_sae(sae, stats, vH, dev))
        M = np.eye(a.seeds)
        for i, j in itertools.combinations(range(a.seeds), 2):
            t = transfer_T(codes[i], codes[j], K, a.tau, rng)[0]
            M[i, j] = M[j, i] = t
        print(f"\n=== K={K} (SAE width {a.width_mult*K}) : pairwise seed agreement ===", flush=True)
        print("      " + " ".join(f"s{j:<4d}" for j in range(a.seeds)), flush=True)
        for i in range(a.seeds):
            print(f"s{i:<4d} " + " ".join(f"{M[i,j]:4.2f} " for j in range(a.seeds)), flush=True)
        per_seed = [(M[i].sum() - 1.0) / (a.seeds - 1) for i in range(a.seeds)]
        overall = float(np.mean([M[i, j] for i, j in itertools.combinations(range(a.seeds), 2)]))
        print("per-seed avg: " + " ".join(f"s{i}={per_seed[i]:.3f}" for i in range(a.seeds)), flush=True)
        print(f"OVERALL T_seed (K={K}) = {overall:.4f}", flush=True)
        for i in range(a.seeds):
            rows.append({"K": K, "seed": i, "avg_agreement": round(float(per_seed[i]), 4)})
        rows.append({"K": K, "seed": "OVERALL", "avg_agreement": round(overall, 4)})

    with open(os.path.join(a.out, f"seed_detail_{a.model}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["K", "seed", "avg_agreement"]); w.writeheader(); w.writerows(rows)
    print(f"\nOK wrote {a.out}/seed_detail_{a.model}.csv", flush=True)


if __name__ == "__main__":
    main()
