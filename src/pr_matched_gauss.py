#!/usr/bin/env python
"""PR-matched Gaussian null for the SAE-over-PCA advantage (answers reviewer R2-W5).
Matches the Gaussian surrogate to the TRAINED spectrum (PR ~28.2), not the untrained one (PR ~2.8)."""
from __future__ import annotations
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A


def part_ratio(H):
    Hc = H - H.mean(0)
    s = np.linalg.svd(Hc, full_matrices=False, compute_uv=False).astype(np.float64)
    lam = s ** 2
    return float((lam.sum() ** 2) / ((lam ** 2).sum() + 1e-12))


def cov_half(M):
    C = (M.T @ M) / max(M.shape[0] - 1, 1)
    w, U = np.linalg.eigh(C)
    w = np.clip(w, 0.0, None)
    return (U * np.sqrt(w)) @ U.T


def gauss_pair(vA, vB, n_train, n_val, rng):
    dA = vA.shape[1]
    cA, cB = vA - vA.mean(0), vB - vB.mean(0)
    M = np.concatenate([cA, cB], axis=1)
    H = cov_half(M).astype(np.float32)
    def draw(n):
        Z = rng.standard_normal((n, M.shape[1])).astype(np.float32)
        G = Z @ H
        return G[:, :dA], G[:, dA:]
    return draw(n_train), draw(n_val)


def codes_for(tH, vH, K, width_mult, steps, lr, dev):
    comps = A.fit_pca(tH, K)
    sae, stats = A.train_sae(tH, width_mult * K, K, steps, lr, 0, dev)
    return {"pca": A.encode_pca(comps, vH),
            "sae_topk": A.encode_sae(sae, stats, vH, dev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--Ks", default="16,64,128,256")
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--gauss-draws", type=int, default=3)
    ap.add_argument("--out", default="results_prgauss")
    args = ap.parse_args()
    Ks = [int(x) for x in args.Ks.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    def present(k):
        return os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))
    pairs = [(a, b) for (a, b) in A.SCALE_PAIRS if present(a) and present(b)]
    print(f"device={dev} rho={args.rho} Ks={Ks} | {len(pairs)} scale pairs", flush=True)
    if not pairs:
        print("NO trained scale pairs found."); return

    rows = []
    for (a, b) in pairs:
        vA, tA = A.load_split(args.acts_dir, a, args.rho)
        vB, tB = A.load_split(args.acts_dir, b, args.rho)
        vA, tA, vB, tB = vA[:args.n_val], tA[:args.n_train], vB[:args.n_val], tB[:args.n_train]
        pr_tr = (part_ratio(vA), part_ratio(vB))
        for K in Ks:
            Ct = {a: codes_for(tA, vA, K, args.width_mult, args.sae_steps, args.lr, dev),
                  b: codes_for(tB, vB, K, args.width_mult, args.sae_steps, args.lr, dev)}
            g_fas = {"pca": [], "sae_topk": []}; g_pr = []
            for dnum in range(args.gauss_draws):
                (gtA, gtB), (gvA, gvB) = gauss_pair(vA, vB, args.n_train, args.n_val,
                                                    np.random.default_rng(2000 + dnum))
                Cg = {a: codes_for(gtA, gvA, K, args.width_mult, args.sae_steps, args.lr, dev),
                      b: codes_for(gtB, gvB, K, args.width_mult, args.sae_steps, args.lr, dev)}
                for dec in ("pca", "sae_topk"):
                    g_fas[dec].append(A.matched_fraction(Cg[a][dec], Cg[b][dec], K, args.tau))
                if K == Ks[0]:
                    g_pr.append((part_ratio(gvA), part_ratio(gvB)))
            for dec in ("pca", "sae_topk"):
                fas_t = A.matched_fraction(Ct[a][dec], Ct[b][dec], K, args.tau)
                gm, gs = float(np.mean(g_fas[dec])), float(np.std(g_fas[dec]))
                rows.append({"A": a, "B": b, "K": K, "decomp": dec,
                             "fas_trained": round(fas_t, 4),
                             "fas_gauss_mean": round(gm, 4), "fas_gauss_std": round(gs, 4),
                             "pr_trained_A": round(pr_tr[0], 2),
                             "pr_gauss_A": round(float(np.mean([p[0] for p in g_pr])), 2) if g_pr else -1})
                print(f"  {a:11s}->{b:11s} K={K:3d} {dec:8s} trained={fas_t:.3f} "
                      f"gauss(PR-matched)={gm:.3f}+-{gs:.3f}", flush=True)

    with open(os.path.join(args.out, "pr_gauss.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n=== SAE-minus-PCA cross-scale FAS gap (mean over pairs) ===", flush=True)
    print(f"{'K':>4} | {'trained':>14} {'gauss(PR~28)':>14}", flush=True)
    for K in Ks:
        sae_t = np.mean([r["fas_trained"] for r in rows if r["K"] == K and r["decomp"] == "sae_topk"])
        pca_t = np.mean([r["fas_trained"] for r in rows if r["K"] == K and r["decomp"] == "pca"])
        sae_g = np.mean([r["fas_gauss_mean"] for r in rows if r["K"] == K and r["decomp"] == "sae_topk"])
        pca_g = np.mean([r["fas_gauss_mean"] for r in rows if r["K"] == K and r["decomp"] == "pca"])
        print(f"{K:>4} | {sae_t - pca_t:>+14.3f} {sae_g - pca_g:>+14.3f}", flush=True)
    prt = np.mean([r["pr_trained_A"] for r in rows])
    prg = np.mean([r["pr_gauss_A"] for r in rows if r["pr_gauss_A"] > 0])
    print(f"\nmean participation ratio (A): trained={prt:.1f}  gauss={prg:.1f}", flush=True)
    print(f"wrote {args.out}/pr_gauss.csv", flush=True)


if __name__ == "__main__":
    main()
