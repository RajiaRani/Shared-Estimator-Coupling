"""Per-model effective rank + spectral flatness for all 9 models on a corpus.
Feeds the partial-correlation-controlling-for-rank test and the degeneracy analysis."""
import argparse, csv, os
import numpy as np
import analyze_real as A


def eff_ranks(H, n=10000):
    H = H[:n]
    Hc = H - H.mean(0)
    s = np.linalg.svd(Hc, full_matrices=False, compute_uv=False)
    lam = (s.astype(np.float64)) ** 2
    pr = float((lam.sum() ** 2) / ((lam ** 2).sum() + 1e-12))
    stable = float(lam.sum() / (lam.max() + 1e-12))
    lam = lam[lam > 1e-12]
    flat = float(np.exp(np.mean(np.log(lam))) / (lam.mean() + 1e-12))  # geo/arith mean: 0=degenerate,1=uniform
    return pr, stable, flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--out", default="results/rank_all.csv")
    args = ap.parse_args()
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    rows = []
    for k in keys:
        vH, _ = A.load_split(args.acts_dir, k, args.rho)
        pr, stable, flat = eff_ranks(vH)
        fam = "CLIP" if k in A.CLIP else "DINO"
        rows.append({"model": k, "family": fam, "PR": round(pr, 3),
                     "stable_rank": round(stable, 3), "spectral_flatness": round(flat, 4)})
        print(f"  {k:12s} PR={pr:.1f} stable={stable:.1f} flatness={flat:.4f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "family", "PR", "stable_rank", "spectral_flatness"])
        w.writeheader(); w.writerows(rows)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
