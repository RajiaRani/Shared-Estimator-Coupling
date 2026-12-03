#!/usr/bin/env python
"""EXPERIMENT (3): real-activation non-diagnosticity sweep (upgrades the Gaussian simulation)."""
import argparse, csv, os
import numpy as np
import analyze_real as A


def mean_abs_col_corr(Xa, Xb):
    a = Xa - Xa.mean(0)
    b = Xb - Xb.mean(0)
    a = a / (np.linalg.norm(a, axis=0, keepdims=True) + 1e-8)
    b = b / (np.linalg.norm(b, axis=0, keepdims=True) + 1e-8)
    return float(np.abs((a * b).sum(0)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--model", default="clip_l14")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=40)
    ap.add_argument("--N", type=int, default=1500)
    ap.add_argument("--M", type=int, default=80)
    ap.add_argument("--betas", default="0.0,0.12,0.25,0.38,0.5,0.62,0.75,0.88,1.0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_inject")
    args = ap.parse_args()
    betas = [float(x) for x in args.betas.split(",")]
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    vH, _ = A.load_split(args.acts_dir, args.model, args.rho)
    vH = vH.astype(np.float64)
    N = min(args.N, vH.shape[0])
    order = np.argsort(vH.var(0))[::-1][:args.K]
    Z0 = vH[:N][:, order]
    Z0 = (Z0 - Z0.mean(0)) / (Z0.std(0) + 1e-8)
    print(f"real latent from {args.model}: Z0 shape={Z0.shape} (N x K)", flush=True)

    rows = []
    for beta in betas:
        sf, tr, th = [], [], []
        for _ in range(args.M):
            r_i = rng.uniform(0.25, 0.95)
            theta_i = rng.uniform(0.05, 0.95)
            sd = 2.0 * (1.0 - r_i)
            nA = rng.standard_normal(Z0.shape) * sd
            nB = rng.standard_normal(Z0.shape) * sd
            nT = rng.standard_normal(Z0.shape) * sd
            seedA, seedB = Z0 + nA, Z0 + nB
            w_i = 0.4 + 0.6 * beta * theta_i
            adj = w_i * Z0 + nT
            sf.append(mean_abs_col_corr(seedA, seedB))
            tr.append(mean_abs_col_corr(seedA, adj))
            th.append(theta_i)
        shared_r = float(np.corrcoef(sf, tr)[0, 1])
        indep_r = float(np.corrcoef(th, tr)[0, 1])
        rows.append({"beta": beta, "shared_r": round(shared_r, 3), "indep_r": round(indep_r, 3)})
        print(f"  beta={beta:.2f}  shared_r={shared_r:+.3f}  indep_r={indep_r:+.3f}", flush=True)

    fp = os.path.join(args.out, f"inject_{args.model}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["beta", "shared_r", "indep_r"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {fp}", flush=True)


if __name__ == "__main__":
    main()
