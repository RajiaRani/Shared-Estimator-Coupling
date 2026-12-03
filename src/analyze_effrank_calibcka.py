#!/usr/bin/env python
"""E2 (Wk-1): effective-rank mechanism + Aristotelian-style calibrated cross-scale CKA."""
from __future__ import annotations
import argparse, csv, os
import numpy as np
import analyze_real as A


def eff_ranks(H, n=None):
    if n:
        H = H[:n]
    Hc = H - H.mean(0)
    s = np.linalg.svd(Hc, full_matrices=False, compute_uv=False)
    lam = s.astype(np.float64) ** 2
    pr = float((lam.sum() ** 2) / ((lam ** 2).sum() + 1e-12))
    stable = float(lam.sum() / (lam.max() + 1e-12))
    return pr, stable


def load_val(acts_dir, key, rho, n):
    d = np.load(os.path.join(acts_dir, f"acts_{key}.npz"))
    return d[f"val_rho{rho}"].astype(np.float32)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rand-dir", default="activations_rand")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--n-val", type=int, default=10000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rho, n = args.rho, args.n_val
    keys = [k for k in A.CLIP + A.DINO
            if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))
            and os.path.exists(os.path.join(args.rand_dir, f"acts_{k}.npz"))]
    print(f"models in BOTH dirs: {keys} | rho={rho}", flush=True)
    os.makedirs(args.out, exist_ok=True)

    tv, rv = {}, {}
    erows = []
    for k in keys:
        tv[k] = load_val(args.acts_dir, k, rho, n)
        rv[k] = load_val(args.rand_dir, k, rho, n)
        D = tv[k].shape[1]
        pr_t, sr_t = eff_ranks(tv[k]); pr_r, sr_r = eff_ranks(rv[k])
        erows.append({"model": k, "D": D,
                      "pr_trained": round(pr_t, 2), "pr_untrained": round(pr_r, 2),
                      "pr_trained_norm": round(pr_t / D, 4), "pr_untrained_norm": round(pr_r / D, 4),
                      "stable_trained": round(sr_t, 2), "stable_untrained": round(sr_r, 2)})
        print(f"  {k:12s} D={D:5d}  PR trained={pr_t:7.1f} untrained={pr_r:7.1f}  "
              f"(norm {pr_t/D:.3f} vs {pr_r/D:.3f})  stable {sr_t:6.1f} vs {sr_r:6.1f}", flush=True)

    crows = []
    for a, b in A.SCALE_PAIRS:
        if a not in tv or b not in tv:
            continue
        tc = A.linear_cka(tv[a], tv[b]); uc = A.linear_cka(rv[a], rv[b])
        tm = A.mutual_knn(tv[a], tv[b]); um = A.mutual_knn(rv[a], rv[b])
        crows.append({"A": a, "B": b,
                      "trained_cka": round(tc, 4), "untrained_cka": round(uc, 4),
                      "calibrated_cka": round(tc - uc, 4),
                      "trained_mknn": round(tm, 4), "untrained_mknn": round(um, 4),
                      "calibrated_mknn": round(tm - um, 4)})
        print(f"  scale {a:10s}->{b:10s}: cka train={tc:.3f} untrain={uc:.3f} "
              f"(calib {tc-uc:+.3f}) | mknn train={tm:.3f} untrain={um:.3f} (calib {tm-um:+.3f})",
              flush=True)

    with open(os.path.join(args.out, "effrank_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(erows[0].keys())); w.writeheader(); w.writerows(erows)
    with open(os.path.join(args.out, "calibcka_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crows[0].keys())); w.writeheader(); w.writerows(crows)

    mc = np.mean([r["calibrated_cka"] for r in crows]) if crows else float("nan")
    print(f"\nwrote {args.out}/effrank_real.csv + calibcka_real.csv", flush=True)
    print(f"mean calibrated cross-scale CKA (trained - untrained) = {mc:+.3f}", flush=True)
    print("MECHANISM CONFIRMED if trained PR/stable-rank > untrained AND calibrated CKA is "
          "negative (training pushes cross-scale similarity BELOW the architectural baseline).",
          flush=True)


if __name__ == "__main__":
    main()
