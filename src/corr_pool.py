#!/usr/bin/env python
"""Pool the mean-pool per-corpus CSVs to the n=21 headline correlations (CPU, run locally)."""
import argparse, csv, glob, os
import numpy as np

MEASURES = [("corr_seedfloor", "activation seed floor"),
            ("decoder_cos",      "decoder cosine (weight)"),
            ("decoder_subspace", "decoder subspace (weight)"),
            ("decoder_contain",  "split-robust containment (weight)")]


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


def _rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def pearson(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def cluster_boot(rows, key, B=10000, seed=0):
    models = sorted({r["model"] for r in rows})
    by = {m: [r for r in rows if r["model"] == m] for m in models}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        samp = []
        for m in rng.choice(models, size=len(models), replace=True):
            samp.extend(by[m])
        x = np.array([r[key] for r in samp]); y = np.array([r["transfer"] for r in samp])
        r = pearson(x, y)
        if not np.isnan(r):
            out.append(r)
    if not out:
        return (float("nan"), float("nan"))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def report(name, rows):
    if not rows:
        print(f"\n[{name}] no rows found\n"); return
    corpora = sorted({r["corpus"] for r in rows})
    models = sorted({r["model"] for r in rows})
    y = np.array([r["transfer"] for r in rows])
    print(f"\n===== {name}  (n={len(rows)}; corpora={corpora}; {len(models)} models) =====")
    print(f"  {'measure':<34} {'Pearson':>8} {'Spearman':>9}   95% CI (cluster boot over models)")
    for key, label in MEASURES:
        x = np.array([r[key] for r in rows])
        rp = pearson(x, y); rs = pearson(_rank(x), _rank(y))
        lo, hi = cluster_boot(rows, key)
        flag = "  <- activation" if key == "corr_seedfloor" else ""
        print(f"  {label:<34} {rp:>+8.3f} {rs:>+9.3f}   [{lo:+.2f}, {hi:+.2f}]{flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_meanpool")
    ap.add_argument("--baseline-dir", default="results_contain")
    args = ap.parse_args()
    report("MEAN-POOL readout site", load_rows(args.dir))
    if os.path.isdir(args.baseline_dir):
        report("CLS baseline (paper)", load_rows(args.baseline_dir))
    print("\nRead: if the activation seed floor stays positive AND the three weight-space measures "
          "stay null/negative here as at CLS, the split is NOT a CLS-token artifact -> R1 answered.\n")


if __name__ == "__main__":
    main()
