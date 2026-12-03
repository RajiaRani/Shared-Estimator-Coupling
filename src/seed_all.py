"""Per-model SAE seed floor (identifiability) for ALL 9 models -> densifies Fig-1."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import fas, top_alive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/seed_all.csv")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, width = args.K, args.width_mult * args.K
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"acts={args.acts_dir} rho={args.rho} K={K} models={keys}", flush=True)
    rows = []
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        cds = [A.encode_sae(*A.train_sae(tH, width, K, args.sae_steps, 1e-3, s, dev), vH, dev)
               for s in range(args.seeds)]
        vals = [fas(cds[i][:, top_alive(cds[i], K)], cds[j][:, top_alive(cds[j], K)], args.tau, "hungarian")
                for i in range(len(cds)) for j in range(i + 1, len(cds))]
        fam = "CLIP" if k in A.CLIP else "DINO"
        rows.append({"model": k, "family": fam, "seed_fas_mean": round(float(np.mean(vals)), 4),
                     "seed_fas_std": round(float(np.std(vals)), 4)})
        print(f"  {k:12s} seedFAS={np.mean(vals):.3f} +/- {np.std(vals):.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "family", "seed_fas_mean", "seed_fas_std"])
        w.writeheader(); w.writerows(rows)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
