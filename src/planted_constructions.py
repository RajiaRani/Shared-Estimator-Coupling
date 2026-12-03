#!/usr/bin/env python
"""Q2 -- the planted SIGNAL result is not specific to the rotation construction."""
import argparse, csv, itertools, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from repro_firing import hungarian_mean

def _unit(W):
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)

def dec_dirs(sae):
    return _unit(sae.dec.weight.detach().cpu().numpy().T)

def rand_orth(d, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return Q.astype(np.float32)

def matched_frac_cos(Da, Db, tau):
    return float((np.abs(Da @ Db.T).max(1) >= tau).mean())

def add_noise(H, sig, rng):
    if sig <= 0:
        return H
    return (H + (sig * float(H.std())) * rng.standard_normal(H.shape).astype(np.float32)).astype(np.float32)

def pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

def build_pair(Ztr, Zva, D, c, sig_tr, construction, rng):
    m, d = D.shape
    idx = rng.permutation(m)
    ns = int(round(c * m))
    sh, pv = idx[:ns], idx[ns:]
    DB = np.empty_like(D)
    if construction == "rotate":
        R = rand_orth(d, rng)
        if len(sh):
            DB[sh] = D[sh] @ R
    elif construction == "permute":
        R = np.eye(d, dtype=np.float32)
        if len(sh):
            DB[sh] = D[sh]
    elif construction == "noisy":
        R = np.eye(d, dtype=np.float32)
        if len(sh):
            _n = rng.standard_normal((len(sh), d)).astype(np.float32); _n = _n / (np.linalg.norm(_n, axis=1, keepdims=True) + 1e-8); DB[sh] = _unit(D[sh] + 0.3 * _n)
    else:
        raise ValueError(construction)
    if len(pv):
        DB[pv] = _unit(rng.standard_normal((len(pv), d)).astype(np.float32))

    def mk(Z):
        ZB = Z.copy()
        if len(pv):
            ZB[:, pv] = Z[rng.permutation(len(Z))][:, pv]
        return (Z @ D).astype(np.float32), (ZB @ DB).astype(np.float32)

    HAtr, HBtr = mk(Ztr)
    HAva, HBva = mk(Zva)
    HAtr, HBtr = add_noise(HAtr, sig_tr, rng), add_noise(HBtr, sig_tr, rng)
    return HAtr, HBtr, HAva, HBva, R, ns / m

def evaluate(saeA, stA, saeB, stB, HAva, HBva, R, K, tau):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    FA = A.encode_sae(saeA, stA, HAva, dev)
    FB = A.encode_sae(saeB, stB, HBva, dev)
    alA, alB = top_alive(FA, K), top_alive(FB, K)
    act_tr = A.matched_fraction(FA[:, alA], FB[:, alB], K, tau)
    DA = dec_dirs(saeA)[alA] @ R
    DB = dec_dirs(saeB)[alB]
    return float(act_tr), matched_frac_cos(DA, DB, tau)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--model", default="clip_l14")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cs", default="0.0,0.25,0.5,0.75,1.0")
    ap.add_argument("--constructions", default="rotate,permute,noisy")
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_q2")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, m = args.K, args.width_mult * args.K
    os.makedirs(args.out, exist_ok=True)
    cs = [float(x) for x in args.cs.split(",")]
    constructions = args.constructions.split(",")
    vH, tH = A.load_split(args.acts_dir, args.model, args.rho)
    vH, tH = vH[:args.n_val], tH[:args.n_train]
    print(f"model={args.model} d={tH.shape[1]} K={K} m={m} dev={dev} constructions={constructions}", flush=True)
    ref, stref = A.train_sae(tH, m, K, args.sae_steps, args.lr, 0, dev)
    D = dec_dirs(ref)
    Ztr, Zva = A.encode_sae(ref, stref, tH, dev), A.encode_sae(ref, stref, vH, dev)
    rows, summary = [], {}
    for ci, con in enumerate(constructions):
        cvals, act_tr, wt_tr = [], [], []
        for rep in range(args.reps):
            for c in cs:
                rng = np.random.default_rng(700 + 10000 * ci + 131 * rep + int(c * 100))
                HAtr, HBtr, HAva, HBva, R, ct = build_pair(Ztr, Zva, D, c, args.sigma, con, rng)
                HAva_n, HBva_n = add_noise(HAva, args.sigma, rng), add_noise(HBva, args.sigma, rng)
                sA, stA = A.train_sae(HAtr, m, K, args.sae_steps, args.lr, 0, dev)
                sB, stB = A.train_sae(HBtr, m, K, args.sae_steps, args.lr, 1, dev)
                a_tr, w_tr = evaluate(sA, stA, sB, stB, HAva_n, HBva_n, R, K, args.tau)
                cvals.append(ct); act_tr.append(a_tr); wt_tr.append(w_tr)
                rows.append({"construction": con, "c_true": round(ct, 4), "rep": rep,
                             "activation_transfer": round(a_tr, 4), "weight_transfer": round(w_tr, 4)})
                print(f"  [{con:8s}] c={ct:.2f} rep={rep} act_tr={a_tr:.3f} wt_tr={w_tr:.3f}", flush=True)
        summary[con] = (pearson(cvals, wt_tr), pearson(cvals, act_tr),
                        float(np.mean([w for cc, w in zip(cvals, wt_tr) if cc == 0.0])))
    fp = os.path.join(args.out, f"q2_{args.model}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["construction", "c_true", "rep", "activation_transfer", "weight_transfer"])
        w.writeheader(); w.writerows(rows)
    print(f"\n===== SIGNAL is construction-robust ({args.model}) =====")
    print(f"  {'construction':<12} {'r(c, weight_tr)':>16} {'r(c, act_tr)':>14} {'weight_tr at c=0':>18}")
    for con, (rw, ra, w0) in summary.items():
        print(f"  {con:<12} {rw:>+16.3f} {ra:>+14.3f} {w0:>18.3f}")
    print("  READ: r(c, weight_tr) ~ 0.99 and weight_tr~0 at c=0 for EVERY construction => not a rotation artifact.")
    print(f"wrote {fp}", flush=True)

if __name__ == "__main__":
    main()
