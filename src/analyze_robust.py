#!/usr/bin/env python
"""Aggregate results_robust/robust_*.csv into the paper's robustness + deconfounding tables.
Pure numpy/scipy; runs in seconds on the login node. No GPU.
"""
import argparse, csv, glob, os
import numpy as np
from scipy.stats import pearsonr


def partial_r(x, y, Z):
    """Correlation of x,y after linearly regressing out covariates Z (n x k)."""
    Z1 = np.column_stack([np.ones(len(x)), Z])
    bx = np.linalg.lstsq(Z1, x, rcond=None)[0]
    by = np.linalg.lstsq(Z1, y, rcond=None)[0]
    rx, ry = x - Z1 @ bx, y - Z1 @ by
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_robust")
    args = ap.parse_args()
    rows = []
    for fp in sorted(glob.glob(os.path.join(args.dir, "robust_*.csv"))):
        with open(fp) as f:
            rows.extend(list(csv.DictReader(f)))
    print(f"loaded {len(rows)} rows from {args.dir}")

    def num(v):
        try:
            return float(v)
        except (ValueError, TypeError):
            return np.nan

    def subset(K=None, tau=None, need_transfer=True):
        out = []
        for d in rows:
            if K is not None and int(d["K"]) != K:
                continue
            if tau is not None and abs(float(d["tau"]) - tau) > 1e-6:
                continue
            if need_transfer and d["transfer"] in ("", "None"):
                continue
            out.append(d)
        return out

    def arr(recs, col):
        return np.array([num(d[col]) for d in recs])

    Ks = sorted({int(d["K"]) for d in rows})
    taus = sorted({float(d["tau"]) for d in rows})

    print("\n=== (1) K-robustness: Pearson r(transfer, measure) at tau=0.5, pooled ===")
    print(f"{'K':>4} | {'n':>3} {'r(corr)':>9} {'r(firing)':>10} {'r(decoder)':>11}")
    for K in Ks:
        s = subset(K=K, tau=0.5)
        t = arr(s, "transfer")
        rc = pearsonr(arr(s, "corr_seedfloor"), t)[0]
        rf = pearsonr(arr(s, "firing_jaccard"), t)[0]
        rd = pearsonr(arr(s, "decoder_cos"), t)[0]
        print(f"{K:>4} | {len(s):>3} {rc:>+9.3f} {rf:>+10.3f} {rd:>+11.3f}")

    print("\n=== (2) tau-robustness at K=64, pooled ===")
    print(f"{'tau':>4} | {'n':>3} {'r(corr)':>9} {'r(firing)':>10} {'r(decoder)':>11}")
    for tau in taus:
        s = subset(K=64, tau=tau)
        t = arr(s, "transfer")
        rc = pearsonr(arr(s, "corr_seedfloor"), t)[0]
        rf = pearsonr(arr(s, "firing_jaccard"), t)[0]
        rd = pearsonr(arr(s, "decoder_cos"), t)[0]
        print(f"{tau:>4.1f} | {len(s):>3} {rc:>+9.3f} {rf:>+10.3f} {rd:>+11.3f}")

    s = subset(K=64, tau=0.5)
    t = arr(s, "transfer")
    corr, dec = arr(s, "corr_seedfloor"), arr(s, "decoder_cos")
    proxies = {p: arr(s, p) for p in ["PR", "EV", "firing_rate", "var", "alive"]}
    dropped = [p for p, v in proxies.items() if np.nanstd(v) < 1e-9]
    proxies = {p: v for p, v in proxies.items() if np.nanstd(v) >= 1e-9}
    if dropped:
        print(f"(dropped constant covariates: {dropped})")

    print(f"\n=== (3) reliability loading of each measure (K=64, tau=0.5, n={len(s)}) ===")
    for name, v in [("corr_seedfloor", corr), ("decoder_cos", dec)]:
        parts = "  ".join(f"r(_,{p})={pearsonr(v, proxies[p])[0]:+.2f}" for p in proxies)
        print(f"  {name:15s} {parts}")

    print(f"\n=== (4) deconfounding: partial r(transfer, X | controls), K=64 tau=0.5 n={len(s)} ===")
    Zall = np.column_stack([proxies[p] for p in proxies])
    print(f"  raw  r(corr,   transfer) = {pearsonr(corr, t)[0]:+.3f}")
    for p in proxies:
        print(f"       | control {p:11s} = {partial_r(corr, t, proxies[p][:, None]):+.3f}")
    print(f"       | control ALL ({len(proxies)})  = {partial_r(corr, t, Zall):+.3f}")
    print(f"  raw  r(decoder,transfer) = {pearsonr(dec, t)[0]:+.3f}")
    print(f"       | control ALL ({len(proxies)})  = {partial_r(dec, t, Zall):+.3f}")

    print(f"\n=== (5) per-corpus r(measure, transfer) at K=64, tau=0.5 ===")
    for name, col in [("corr_seedfloor", "corr_seedfloor"), ("firing_jaccard", "firing_jaccard"),
                      ("decoder_cos", "decoder_cos")]:
        parts = []
        for c in sorted({d["corpus"] for d in s}):
            sc = [d for d in s if d["corpus"] == c]
            parts.append(f"{c}={pearsonr(arr(sc, col), arr(sc, 'transfer'))[0]:+.2f}(n={len(sc)})")
        print(f"  {name:15s} " + "  ".join(parts))


if __name__ == "__main__":
    main()
