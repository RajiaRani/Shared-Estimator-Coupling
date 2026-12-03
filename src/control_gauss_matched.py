#!/usr/bin/env python
"""Rank/spectrum-matched Gaussian control for the budget (SAE-vs-PCA) cross-scale finding.

Addresses the reviewer concern that the random-init null is nearly rank-degenerate
(participation ratio ~2-4), so "a random-weight baseline reproduces the SAE>PCA advantage"
might be a covariance-collapse artifact rather than architecture.

For each cross-scale pair (A,B) we compare THREE data sources through the SAME
PCA / top-K SAE / activation-correlation matcher used in the paper:
  trained  : real trained-model activations            (activations/)
  randinit : untrained-ViT activations, single seed     (activations_rand/)
  gauss    : a joint Gaussian surrogate matched to the randinit pair's FULL second-order
             structure -- each rung's covariance spectrum AND the cross-rung covariance on
             the matched (shared-order) images -- but with NO architecture and nothing learned.

If gauss reproduces randinit's cross-scale FAS and the SAE>PCA-vs-K gap, the untrained
null's correspondence is entirely second-order (matched spectra + linear cross-correlation),
so it BOUNDS but does not isolate an architectural contribution -- exactly the caveat the
paper flags, now demonstrated. Multiple Gaussian draws give the null's sampling spread.

Cheap: no forward passes; reuses cached activations. GPU only speeds the SAE fits.
"""
from __future__ import annotations
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A   # reuse load_split / fit_pca / encode_pca / train_sae / encode_sae /
                           # matched_fraction / CLIP / DINO / SCALE_PAIRS


def part_ratio(H):
    """Participation ratio (effective rank) of centered H via singular values."""
    Hc = H - H.mean(0)
    s = np.linalg.svd(Hc, full_matrices=False, compute_uv=False).astype(np.float64)
    lam = s ** 2
    return float((lam.sum() ** 2) / ((lam ** 2).sum() + 1e-12))


def cov_half(M):
    """PSD square root of the covariance of centered matrix M (rows=samples)."""
    C = (M.T @ M) / max(M.shape[0] - 1, 1)
    w, U = np.linalg.eigh(C)                 # C is symmetric PSD
    w = np.clip(w, 0.0, None)
    return (U * np.sqrt(w)) @ U.T            # (D, D) symmetric sqrt


def gauss_pair(vA, vB, n_train, n_val, rng):
    """Joint Gaussian surrogate matched to the FULL second-order structure of the
    matched (same-row) pair [vA | vB]: within-rung spectra + cross-rung covariance.
    Returns (gtA, gtB) train and (gvA, gvB) val draws for the SAE/PCA protocol."""
    dA = vA.shape[1]
    cA, cB = vA - vA.mean(0), vB - vB.mean(0)
    M = np.concatenate([cA, cB], axis=1)     # (N, dA+dB), shared rows = shared images
    H = cov_half(M).astype(np.float32)       # (dA+dB, dA+dB)
    def draw(n):
        Z = rng.standard_normal((n, M.shape[1])).astype(np.float32)
        G = Z @ H
        return G[:, :dA], G[:, dA:]
    return draw(n_train), draw(n_val)


def codes_for(tH, vH, K, width_mult, steps, lr, dev):
    """Fit PCA + top-K SAE on train split tH, encode val split vH. Returns {'pca','sae_topk'}."""
    comps = A.fit_pca(tH, K)
    sae, stats = A.train_sae(tH, width_mult * K, K, steps, lr, 0, dev)
    return {"pca": A.encode_pca(comps, vH),
            "sae_topk": A.encode_sae(sae, stats, vH, dev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rand-dir", default="activations_rand")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--Ks", default="16,64,128,256")
    ap.add_argument("--tau", type=float, default=0.3)          # same matcher tau as analyze_real
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--gauss-draws", type=int, default=3)
    ap.add_argument("--out", default="results_control")
    args = ap.parse_args()
    Ks = [int(x) for x in args.Ks.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    os.makedirs(args.out, exist_ok=True)

    def present(d, k):
        return os.path.exists(os.path.join(d, f"acts_{k}.npz"))
    pairs = [(a, b) for (a, b) in A.SCALE_PAIRS
             if present(args.acts_dir, a) and present(args.acts_dir, b)
             and present(args.rand_dir, a) and present(args.rand_dir, b)]
    print(f"device={dev} rho={args.rho} Ks={Ks} | {len(pairs)} scale pairs in BOTH dirs", flush=True)
    if not pairs:
        print("NO pairs with both trained and random-init activations -- run extract_randinit first.")
        return

    rows = []
    for (a, b) in pairs:
        vA_t, tA_t = A.load_split(args.acts_dir, a, args.rho)
        vB_t, tB_t = A.load_split(args.acts_dir, b, args.rho)
        vA_r, tA_r = A.load_split(args.rand_dir, a, args.rho)
        vB_r, tB_r = A.load_split(args.rand_dir, b, args.rho)
        vA_t, tA_t, vB_t, tB_t = vA_t[:args.n_val], tA_t[:args.n_train], vB_t[:args.n_val], tB_t[:args.n_train]
        vA_r, tA_r, vB_r, tB_r = vA_r[:args.n_val], tA_r[:args.n_train], vB_r[:args.n_val], tB_r[:args.n_train]
        pr = {"trained": (part_ratio(vA_t), part_ratio(vB_t)),
              "randinit": (part_ratio(vA_r), part_ratio(vB_r))}
        for K in Ks:
            Ct = {a: codes_for(tA_t, vA_t, K, args.width_mult, args.sae_steps, args.lr, dev),
                  b: codes_for(tB_t, vB_t, K, args.width_mult, args.sae_steps, args.lr, dev)}
            Cr = {a: codes_for(tA_r, vA_r, K, args.width_mult, args.sae_steps, args.lr, dev),
                  b: codes_for(tB_r, vB_r, K, args.width_mult, args.sae_steps, args.lr, dev)}
            g_pr = []
            g_fas = {"pca": [], "sae_topk": []}
            for dnum in range(args.gauss_draws):
                (gtA, gtB), (gvA, gvB) = gauss_pair(vA_r, vB_r, args.n_train, args.n_val,
                                                    np.random.default_rng(1000 + dnum))
                Cg = {a: codes_for(gtA, gvA, K, args.width_mult, args.sae_steps, args.lr, dev),
                      b: codes_for(gtB, gvB, K, args.width_mult, args.sae_steps, args.lr, dev)}
                for dec in ("pca", "sae_topk"):
                    g_fas[dec].append(A.matched_fraction(Cg[a][dec], Cg[b][dec], K, args.tau))
                if K == Ks[0]:
                    g_pr.append((part_ratio(gvA), part_ratio(gvB)))
            for dec in ("pca", "sae_topk"):
                fas_t = A.matched_fraction(Ct[a][dec], Ct[b][dec], K, args.tau)
                fas_r = A.matched_fraction(Cr[a][dec], Cr[b][dec], K, args.tau)
                gm, gs = float(np.mean(g_fas[dec])), float(np.std(g_fas[dec]))
                rows.append({"A": a, "B": b, "K": K, "decomp": dec,
                             "fas_trained": round(fas_t, 4),
                             "fas_randinit": round(fas_r, 4),
                             "fas_gauss_mean": round(gm, 4), "fas_gauss_std": round(gs, 4),
                             "pr_trained_A": round(pr["trained"][0], 2),
                             "pr_randinit_A": round(pr["randinit"][0], 2),
                             "pr_gauss_A": round(float(np.mean([p[0] for p in g_pr])), 2) if g_pr else -1})
                print(f"  {a:11s}->{b:11s} K={K:3d} {dec:8s}  "
                      f"trained={fas_t:.3f} randinit={fas_r:.3f} gauss={gm:.3f}+-{gs:.3f}", flush=True)

    with open(os.path.join(args.out, "control_gauss.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n=== SAE-minus-PCA cross-scale FAS gap (mean over pairs), by source ===", flush=True)
    print(f"{'K':>4} | {'trained':>16} {'randinit':>16} {'gauss':>16}", flush=True)
    for K in Ks:
        line = {}
        for src, mkey in [("trained", "fas_trained"), ("randinit", "fas_randinit"),
                          ("gauss", "fas_gauss_mean")]:
            sae = np.mean([r[mkey] for r in rows if r["K"] == K and r["decomp"] == "sae_topk"])
            pca = np.mean([r[mkey] for r in rows if r["K"] == K and r["decomp"] == "pca"])
            line[src] = sae - pca
        print(f"{K:>4} | {line['trained']:>+16.3f} {line['randinit']:>+16.3f} {line['gauss']:>+16.3f}",
              flush=True)
    prt = np.mean([r["pr_trained_A"] for r in rows]); prr = np.mean([r["pr_randinit_A"] for r in rows])
    prg = np.mean([r["pr_gauss_A"] for r in rows if r["pr_gauss_A"] > 0])
    print(f"\nmean participation ratio (A rung): trained={prt:.1f}  randinit={prr:.1f}  gauss={prg:.1f}",
          flush=True)
    print(f"wrote {args.out}/control_gauss.csv", flush=True)
    print("\nREAD: if the gauss SAE-minus-PCA gap tracks randinit's across K, the untrained null's "
          "cross-scale advantage is fully second-order (matched spectra + cross-cov) -> it BOUNDS but "
          "does not isolate architecture (sharpens the paper's caveat). If gauss < randinit, there is "
          "structure beyond the spectrum.", flush=True)


if __name__ == "__main__":
    main()
