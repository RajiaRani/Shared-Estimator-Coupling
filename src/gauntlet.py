#!/usr/bin/env python
"""Symmetric robustness gauntlet for the estimator-swap result (CPU-only, no GPU, no SAE training).
Reads existing contain_<corpus>.csv (from indep_containment.py). For EACH reproducibility estimator
(activation seed floor + 3 weight-space measures) runs the SAME battery vs the SAME activation transfer:
  Exp4 per-corpus+pooled | Exp5 family-stratified | Exp3 leave-one-out | Exp6 capacity residualization."""
import argparse, csv, glob, os
import numpy as np

MEASURES = [("corr_seedfloor",   "activation seed floor  (SHARED)"),
            ("decoder_cos",       "decoder cosine        (weight)"),
            ("decoder_subspace",  "decoder subspace      (weight)"),
            ("decoder_contain",   "containment           (weight)")]

DIM = {"clip_b16": 768, "clip_l14": 1024, "clip_h14": 1280, "clip_g14": 1408, "clip_bigg14": 1664,
       "dino_s": 384, "dino_b": 768, "dino_l": 1024, "dino_g": 1536}


def fam(m):
    return "CLIP" if m.startswith("clip") else "DINO"


def load_rows(d):
    rows = []
    for fp in sorted(glob.glob(os.path.join(d, "contain_*.csv"))):
        with open(fp) as f:
            for r in csv.DictReader(f):
                if r.get("transfer", "") in ("", None):
                    continue
                try:
                    rec = {"corpus": r["corpus"], "model": r["model"], "transfer": float(r["transfer"])}
                    for k, _ in MEASURES:
                        rec[k] = float(r[k])
                    rows.append(rec)
                except (KeyError, ValueError):
                    continue
    return rows


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    rank = lambda a: np.argsort(np.argsort(a)).astype(float)
    return pearson(rank(x), rank(y))


def residualize(y, cov):
    A = np.column_stack([np.ones(len(y)), np.asarray(cov, float)])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def loo(x, y, groups=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    if groups is None:
        for i in range(len(x)):
            out.append((pearson(np.delete(x, i), np.delete(y, i)), f"obs{i}"))
    else:
        for g in sorted(set(groups)):
            keep = np.array([gg != g for gg in groups])
            out.append((pearson(x[keep], y[keep]), g))
    vals = [(r, g) for r, g in out if not np.isnan(r)]
    lo = min(vals, key=lambda t: t[0]); hi = max(vals, key=lambda t: t[0])
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_contain")
    args = ap.parse_args()
    rows = load_rows(args.dir)
    if not rows:
        print(f"no rows in {args.dir}/contain_*.csv"); return

    corpora = sorted({r["corpus"] for r in rows})
    models = [r["model"] for r in rows]
    fams = [fam(m) for m in models]
    logd = np.log([DIM.get(m, np.nan) for m in models])
    famnum = np.array([0.0 if f == "CLIP" else 1.0 for f in fams])
    T = np.array([r["transfer"] for r in rows])

    print(f"\n{'='*92}\nGAUNTLET  dir={args.dir}  n={len(rows)}  corpora={corpora}  "
          f"(CLIP={fams.count('CLIP')}, DINO={fams.count('DINO')})\n{'='*92}")

    for key, label in MEASURES:
        R = np.array([r[key] for r in rows])
        print(f"\n{'-'*92}\n{label}   vs   fixed activation transfer\n{'-'*92}")
        print(f"  POOLED (n={len(R)})        Pearson {pearson(R,T):+.3f}   Spearman {spearman(R,T):+.3f}")
        for c in corpora:
            m = np.array([r["corpus"] == c for r in rows])
            print(f"    {c:<16} (n={m.sum()})  Pearson {pearson(R[m],T[m]):+.3f}")
        for f in ("CLIP", "DINO"):
            m = np.array([x == f for x in fams])
            xr = R[m]
            note = "  (repro spread %.3f)" % (xr.max() - xr.min()) if m.sum() else ""
            print(f"    {f}-only        (n={m.sum()})  Pearson {pearson(R[m],T[m]):+.3f}{note}")
        (lo_o, lo_ol), (hi_o, hi_ol) = loo(R, T)
        (lo_m, lo_ml), (hi_m, hi_ml) = loo(R, T, groups=models)
        (lo_c, lo_cl), (hi_c, hi_cl) = loo(R, T, groups=[r["corpus"] for r in rows])
        print(f"  LOO drop-1-obs     range [{lo_o:+.3f} .. {hi_o:+.3f}]   (min@{lo_ol}, max@{hi_ol})")
        print(f"  LOO drop-1-model   range [{lo_m:+.3f} .. {hi_m:+.3f}]   (min@drop {lo_ml}, max@drop {hi_ml})")
        print(f"  LOO drop-1-corpus  range [{lo_c:+.3f} .. {hi_c:+.3f}]   (min@drop {lo_cl}, max@drop {hi_cl})")
        rf = pearson(residualize(R, famnum), residualize(T, famnum))
        rd = pearson(residualize(R, logd), residualize(T, logd))
        print(f"  RESIDUALIZED       family-controlled {rf:+.3f}   log(dim)-controlled {rd:+.3f}   (n=21, 1 covariate; directional)")

    print(f"\n{'='*92}\nREAD: activation seed floor should stay strongly positive & stable across every row;")
    print("weight measures should be weak / sign-unstable (that instability IS the honest result).")
    print(f"{'='*92}\n")


if __name__ == "__main__":
    main()
