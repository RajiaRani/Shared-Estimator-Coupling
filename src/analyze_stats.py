#!/usr/bin/env python
"""Wk-2: statistics + matcher hardening for the C1 claim (SAE more budget-robust than PCA)."""
from __future__ import annotations
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A

try:
    from scipy.optimize import linear_sum_assignment
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


def top_alive(F, K, alive_frac=1e-3):
    alive = (np.abs(F) > 1e-6).mean(0) > alive_frac
    idx = np.where(alive)[0]
    if len(idx) == 0:
        idx = np.arange(F.shape[1])
    order = idx[np.argsort(F[:, idx].var(0))[::-1]]
    return order[:K]


def fas(a, b, tau, matcher):
    an, bn = A._colnorm(a), A._colnorm(b)
    S = np.abs(an.T @ bn)
    ka, nb = S.shape
    if ka == 0 or nb == 0:
        return 0.0
    if matcher == "lenient":
        return float((S.max(1) > tau).mean())
    if matcher == "hungarian" and _HAVE_SCIPY:
        r, c = linear_sum_assignment(-S)
        return float((S[r, c] > tau).sum() / ka)
    S = S.copy(); matched = 0
    for _ in range(min(ka, nb)):
        r, c = divmod(int(np.argmax(S)), nb)
        if S[r, c] <= tau:
            break
        matched += 1; S[r, :] = -1.0; S[:, c] = -1.0
    return float(matched / ka)


def fas_draws(a, b, tau, matcher, boot_idx):
    return np.array([fas(a[idx], b[idx], tau, matcher) for idx in boot_idx])


def bh_fdr(pvals, q=0.05):
    p = np.asarray(pvals, dtype=float); n = len(p)
    if n == 0:
        return np.array([], dtype=bool), 0.0
    ranked = np.sort(p)
    thresh = q * (np.arange(1, n + 1) / n)
    passed = ranked <= thresh
    kmax = (np.where(passed)[0].max() + 1) if passed.any() else 0
    crit = ranked[kmax - 1] if kmax > 0 else 0.0
    return (p <= crit), float(crit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K-list", default="16,64,128,256")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--matcher", default="hungarian", choices=["hungarian", "strict", "lenient"])
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rho = args.rho
    Ks = [int(x) for x in args.K_list.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    os.makedirs(args.out, exist_ok=True)
    if args.matcher == "hungarian" and not _HAVE_SCIPY:
        print("WARNING: scipy missing -> hungarian falls back to greedy 1-to-1", flush=True)
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"matcher={args.matcher} tau={args.tau} Ks={Ks} n_boot={args.n_boot} | models={keys}", flush=True)

    Kmax = max(Ks)
    valcache, sae, saestats, pca = {}, {}, {}, {}
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, rho)
        valcache[k] = vH
        pca[k] = A.fit_pca(tH, Kmax)
        sae[k], saestats[k] = A.train_sae(tH, args.width_mult * Kmax, Kmax, args.sae_steps, 1e-3, 0, dev)
        print(f"  fit {k}: d={vH.shape[1]} Nval={vH.shape[0]}", flush=True)

    def codes(k, decomp):
        vH = valcache[k]
        return A.encode_pca(pca[k], vH) if decomp == "pca" else A.encode_sae(sae[k], saestats[k], vH, dev)

    rows, pdiff = [], []
    for a, b in A.SCALE_PAIRS:
        if a not in valcache or b not in valcache:
            continue
        n = min(valcache[a].shape[0], valcache[b].shape[0])
        for K in Ks:
            rec = {"A": a, "B": b, "K": K}
            boot_idx = [rng.integers(0, n, n) for _ in range(args.n_boot)]
            draws = {}
            for decomp in ("sae_topk", "pca"):
                ca, cb = codes(a, decomp)[:n], codes(b, decomp)[:n]
                ia, ib = top_alive(ca, K), top_alive(cb, K)
                aa, bb = ca[:, ia], cb[:, ib]
                pt = fas(aa, bb, args.tau, args.matcher)
                dr = fas_draws(aa, bb, args.tau, args.matcher, boot_idx)
                lo, hi = np.percentile(dr, [2.5, 97.5])
                rec[f"{decomp}_fas"] = round(pt, 4)
                rec[f"{decomp}_lo"] = round(float(lo), 4)
                rec[f"{decomp}_hi"] = round(float(hi), 4)
                draws[decomp] = dr
            diff = draws["sae_topk"] - draws["pca"]
            p = float((diff <= 0).mean())
            rec["sae_minus_pca"] = round(float(diff.mean()), 4)
            rec["p_sae_gt_pca"] = round(p, 4)
            rows.append(rec); pdiff.append(p)
            print(f"  {a:10s}->{b:10s} K={K:3d}: SAE={rec['sae_topk_fas']:.3f}"
                  f"[{rec['sae_topk_lo']:.3f},{rec['sae_topk_hi']:.3f}] "
                  f"PCA={rec['pca_fas']:.3f}[{rec['pca_lo']:.3f},{rec['pca_hi']:.3f}] "
                  f"diff={rec['sae_minus_pca']:+.3f} p={p:.3f}", flush=True)

    sig, crit = bh_fdr(pdiff, q=0.05)
    for r, s in zip(rows, sig):
        r["fdr_sig"] = bool(s)

    srows = []
    for anc in A.ANCHORS:
        if anc not in valcache:
            continue
        _, tH = A.load_split(args.acts_dir, anc, rho)
        cds = []
        for s in range(args.seeds):
            sm, st = A.train_sae(tH, args.width_mult * Kmax, Kmax, args.sae_steps, 1e-3, s, dev)
            cds.append(A.encode_sae(sm, st, valcache[anc], dev))
        seedvals = []
        for i in range(len(cds)):
            for j in range(i + 1, len(cds)):
                ia, ib = top_alive(cds[i], 64), top_alive(cds[j], 64)
                seedvals.append(fas(cds[i][:, ia], cds[j][:, ib], args.tau, args.matcher))
        srows.append({"anchor": anc, "seed_fas_mean": round(float(np.mean(seedvals)), 4),
                      "seed_fas_std": round(float(np.std(seedvals)), 4), "n_seed_pairs": len(seedvals)})
        print(f"  seed {anc}: FAS {np.mean(seedvals):.3f} +/- {np.std(seedvals):.3f} "
              f"({len(seedvals)} pairs)", flush=True)

    def dump(name, data, cols):
        with open(os.path.join(args.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(data)
    cols = ["A", "B", "K", "sae_topk_fas", "sae_topk_lo", "sae_topk_hi",
            "pca_fas", "pca_lo", "pca_hi", "sae_minus_pca", "p_sae_gt_pca", "fdr_sig"]
    dump(f"stats_{args.matcher}.csv", rows, cols)
    dump(f"stats_{args.matcher}_seed.csv", srows, ["anchor", "seed_fas_mean", "seed_fas_std", "n_seed_pairs"])

    nsig = sum(r["fdr_sig"] for r in rows)
    print(f"\nwrote {args.out}/stats_{args.matcher}.csv (+_seed.csv)", flush=True)
    print(f"SAE>PCA survives BH-FDR(q=.05) in {nsig}/{len(rows)} (pair x K) cells (crit p<={crit:.3f})", flush=True)
    print("C1 HOLDS if SAE>PCA is FDR-significant at K>=64 and the SAE CI stays high while PCA's "
          "collapses as K grows (budget-robust). Report these CIs in place of the tildes.", flush=True)


if __name__ == "__main__":
    main()
