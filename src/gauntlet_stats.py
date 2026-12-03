#!/usr/bin/env python
"""Dependence-aware inference for the pooled (n=21) estimator-swap correlations. CPU-only.
Reports r + cluster-bootstrap 95% CI (7 clusters -> wide/coarse) + TWO exact model-level permutation
p-values (unrestricted 7!=5040, and family-stratified 4!x3!=144) + leave-one-model/corpus ranges.
Guards against duplicate (model,corpus) rows and an incomplete grid."""
import argparse, csv, glob, os, itertools
import numpy as np

MEASURES = [("corr_seedfloor",  "activation seed floor (SHARED)"),
            ("decoder_cos",      "decoder cosine       (weight)"),
            ("decoder_subspace", "decoder subspace     (weight)"),
            ("decoder_contain",  "containment          (weight)")]


def model_family(model):
    if model.startswith("clip_"):
        return "CLIP"
    if model.startswith("dino_"):
        return "DINO"
    raise ValueError(f"Unknown model family: {model}")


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


def validate(rows):
    keys = [(r["model"], r["corpus"]) for r in rows]
    dups = sorted({k for k in keys if keys.count(k) > 1})
    if dups:
        raise ValueError(f"Duplicate (model,corpus) rows: {dups}")
    models = sorted({r["model"] for r in rows})
    corpora = sorted({r["corpus"] for r in rows})
    expected, observed = {(m, c) for m in models for c in corpora}, set(keys)
    if expected != observed:
        raise ValueError(f"Incomplete grid. missing={sorted(expected-observed)} extra={sorted(observed-expected)}")
    return models, corpora


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def cluster_boot(rows, key, B, rng):
    models = sorted({r["model"] for r in rows})
    by = {m: [r for r in rows if r["model"] == m] for m in models}
    out = []
    for _ in range(B):
        samp = []
        for m in rng.choice(models, size=len(models), replace=True):
            samp += by[m]
        r = pearson([s[key] for s in samp], [s["transfer"] for s in samp])
        if not np.isnan(r):
            out.append(r)
    return np.percentile(out, [2.5, 97.5])


def _grid(rows, key, models, corpora):
    grid = {(r["model"], r["corpus"]): (r[key], r["transfer"]) for r in rows}
    R = np.array([grid[(m, c)][0] for m in models for c in corpora])
    Tprof = {m: np.array([grid[(m, c)][1] for c in corpora], float) for m in models}
    obs = pearson(R, np.concatenate([Tprof[m] for m in models]))
    return R, Tprof, obs


def exact_perm(rows, key, models, corpora, stratified):
    R, Tprof, obs = _grid(rows, key, models, corpora)
    if stratified:
        fams = {}
        for m in models:
            fams.setdefault(model_family(m), []).append(m)
        order = [m for v in fams.values() for m in v]
        blocks = [list(itertools.permutations(v)) for v in fams.values()]
        combos = [dict(zip(order, [m for blk in combo for m in blk])) for combo in itertools.product(*blocks)]
    else:
        combos = [dict(zip(models, p)) for p in itertools.permutations(models)]
    ge = tot = 0
    for mp in combos:
        rp = pearson(R, np.concatenate([Tprof[mp[m]] for m in models]))
        if np.isnan(rp):
            continue
        tot += 1
        if abs(rp) >= abs(obs) - 1e-12:
            ge += 1
    return obs, ge / tot, tot


def loo_group(rows, key, group):
    x = np.array([r[key] for r in rows]); y = np.array([r["transfer"] for r in rows])
    g = np.array([r[group] for r in rows])
    vals = []
    for gv in sorted(set(g)):
        keep = g != gv
        rr = pearson(x[keep], y[keep])
        if not np.isnan(rr):
            vals.append((rr, gv))
    return min(vals), max(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_contain")
    ap.add_argument("--B", type=int, default=10000)
    args = ap.parse_args()
    rows = load_rows(args.dir)
    if not rows:
        print(f"no rows in {args.dir}/contain_*.csv"); return
    models, corpora = validate(rows)
    fam_counts = {f: sum(model_family(m) == f for m in models) for f in ("CLIP", "DINO")}
    rng = np.random.default_rng(0)

    print(f"\nPooled n={len(rows)} | {len(models)} models {fam_counts} | corpora={corpora} | boot B={args.B}")
    print("  bootstrap: resample whole models (7 clusters -> WIDE/coarse CI, read qualitatively)")
    print("  exact perm: model-level two-sided; unrestricted=all 7! ; stratified=within-family only\n")
    for key, label in MEASURES:
        lo, hi = cluster_boot(rows, key, args.B, rng)
        _, p_un, n_un = exact_perm(rows, key, models, corpora, stratified=False)
        obs, p_st, n_st = exact_perm(rows, key, models, corpora, stratified=True)
        (lm, lml), (hm, hml) = loo_group(rows, key, "model")
        (lc, lcl), (hc, hcl) = loo_group(rows, key, "corpus")
        cross = "  crosses 0" if lo < 0 < hi else ""
        print(f"{label}")
        print(f"   r = {obs:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]{cross}")
        print(f"   exact p:  unrestricted({n_un})={p_un:.4f}   family-stratified({n_st})={p_st:.4f}")
        print(f"   LOO drop-model  [{lm:+.3f}..{hm:+.3f}] (min@{lml},max@{hml})   "
              f"drop-corpus [{lc:+.3f}..{hc:+.3f}] (min@{lcl},max@{hcl})\n")
    print(f"  floors: unrestricted p >= {1/n_un:.4f}  |  stratified p >= {1/n_st:.4f}")
    print("  READ: the family-stratified p is the honest within-family test; the unrestricted p also")
    print("        rewards the between-family offset and must not be your only inferential statistic.\n")


if __name__ == "__main__":
    main()
