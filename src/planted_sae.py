#!/usr/bin/env python
"""PLANTED CROSS-MODEL SAE CORRESPONDENCE BENCHMARK (R3 / Meta fix #2)."""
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


def subspace_contain(Da, Db):
    Qa, _ = np.linalg.qr(Da.T)
    Qb, _ = np.linalg.qr(Db.T)
    ca = float(np.mean(np.sum((Da @ Qb) ** 2, axis=1)))
    cb = float(np.mean(np.sum((Db @ Qa) ** 2, axis=1)))
    return 0.5 * (ca + cb)


def matched_frac_cos(Da, Db, tau):
    return float((np.abs(Da @ Db.T).max(1) >= tau).mean())


def pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def add_noise(H, sig, rng):
    if sig <= 0:
        return H
    return (H + (sig * float(H.std())) * rng.standard_normal(H.shape).astype(np.float32)).astype(np.float32)


def build_pair(Ztr, Zva, D, c, sig_tr, rng):
    m, d = D.shape
    idx = rng.permutation(m)
    ns = int(round(c * m))
    sh, pv = idx[:ns], idx[ns:]
    R = rand_orth(d, rng)
    DB = np.empty_like(D)
    if len(sh):
        DB[sh] = D[sh] @ R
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


def train_models(HAtr, HBtr, m, K, steps, lr, seeds, dev):
    saesA, stsA = [], []
    for s in range(seeds):
        sae, st = A.train_sae(HAtr, m, K, steps, lr, s, dev)
        saesA.append(sae); stsA.append(st)
    saeB, stB = A.train_sae(HBtr, m, K, steps, lr, 0, dev)
    return saesA, stsA, saeB, stB


def evaluate(saesA, stsA, saeB, stB, HAva, HBva, R, K, tau_seed, tau_tr, dev):
    codesA = [A.encode_sae(sae, st, HAva, dev) for sae, st in zip(saesA, stsA)]
    aliveA = [top_alive(F, K) for F in codesA]
    FB = A.encode_sae(saeB, stB, HBva, dev)
    aliveB = top_alive(FB, K)
    act_sf, dec_sf, con_sf = [], [], []
    for i, j in itertools.combinations(range(len(saesA)), 2):
        act_sf.append(A.matched_fraction(codesA[i][:, aliveA[i]], codesA[j][:, aliveA[j]], K, tau_seed))
        Di, Dj = dec_dirs(saesA[i])[aliveA[i]], dec_dirs(saesA[j])[aliveA[j]]
        dec_sf.append(hungarian_mean(np.abs(Di @ Dj.T)))
        con_sf.append(subspace_contain(Di, Dj))
    act_tr = A.matched_fraction(codesA[0][:, aliveA[0]], FB[:, aliveB], K, tau_tr)
    DA = dec_dirs(saesA[0])[aliveA[0]] @ R
    DB = dec_dirs(saeB)[aliveB]
    return dict(act_seedfloor=float(np.mean(act_sf)), dec_seedfloor=float(np.mean(dec_sf)),
                contain_seedfloor=float(np.mean(con_sf)), act_transfer=float(act_tr),
                wt_transfer_cos=hungarian_mean(np.abs(DA @ DB.T)),
                wt_transfer_frac=matched_frac_cos(DA, DB, tau_tr),
                wt_transfer_contain=subspace_contain(DA, DB))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--model", default="clip_l14")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau-seed", type=float, default=0.5)
    ap.add_argument("--tau-transfer", type=float, default=0.3)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cs", default="0.0,0.25,0.5,0.75,1.0")
    ap.add_argument("--sigmas", default="0.0,0.15,0.3,0.45,0.6,0.8,1.0")
    ap.add_argument("--sigma-fixed", type=float, default=0.3)
    ap.add_argument("--c-fixed", type=float, default=0.5)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_planted")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, m = args.K, args.width_mult * args.K
    os.makedirs(args.out, exist_ok=True)
    cs = [float(x) for x in args.cs.split(",")]
    sigmas = [float(x) for x in args.sigmas.split(",")]

    vH, tH = A.load_split(args.acts_dir, args.model, args.rho)
    vH, tH = vH[:args.n_val], tH[:args.n_train]
    print(f"model={args.model} d={tH.shape[1]} K={K} m={m} dev={dev} reps={args.reps}", flush=True)
    ref, stref = A.train_sae(tH, m, K, args.sae_steps, args.lr, 0, dev)
    D = dec_dirs(ref)
    Ztr = A.encode_sae(ref, stref, tH, dev)
    Zva = A.encode_sae(ref, stref, vH, dev)
    print(f"reference SAE fitted: Ztr={Ztr.shape} Zva={Zva.shape}", flush=True)

    rows = []

    def record(sweep, c_true, sig_tr, sig_ev, rep, mm):
        r = dict(sweep=sweep, c_true=round(c_true, 4), sigma_train=sig_tr, sigma_eval=sig_ev, rep=rep)
        r.update({k: round(v, 4) for k, v in mm.items()})
        rows.append(r)
        print(f"  [{sweep}] c={c_true:.2f} sig_tr={sig_tr:.2f} sig_ev={sig_ev:.2f} rep={rep} | "
              f"act_sf={mm['act_seedfloor']:.3f} dec_sf={mm['dec_seedfloor']:.3f} "
              f"act_tr={mm['act_transfer']:.3f} wt_tr={mm['wt_transfer_frac']:.3f}", flush=True)

    print("\n########## SIGNAL sweep (vary true c) ##########", flush=True)
    for rep in range(args.reps):
        for c in cs:
            rng = np.random.default_rng(1000 + 97 * rep + int(c * 100))
            HAtr, HBtr, HAva, HBva, R, ct = build_pair(Ztr, Zva, D, c, args.sigma_fixed, rng)
            HAva_n, HBva_n = add_noise(HAva, args.sigma_fixed, rng), add_noise(HBva, args.sigma_fixed, rng)
            sA, tA, sB, tB = train_models(HAtr, HBtr, m, K, args.sae_steps, args.lr, args.seeds, dev)
            record("signal", ct, args.sigma_fixed, args.sigma_fixed, rep,
                   evaluate(sA, tA, sB, tB, HAva_n, HBva_n, R, K, args.tau_seed, args.tau_transfer, dev))

    print("\n########## NULL_EVAL sweep (c fixed, dictionaries fixed, estimator noise only) ##########", flush=True)
    for rep in range(args.reps):
        rng = np.random.default_rng(2000 + 97 * rep)
        HAtr, HBtr, HAva, HBva, R, ct = build_pair(Ztr, Zva, D, args.c_fixed, 0.0, rng)
        sA, tA, sB, tB = train_models(HAtr, HBtr, m, K, args.sae_steps, args.lr, args.seeds, dev)
        for sg in sigmas:
            rng2 = np.random.default_rng(3000 + 97 * rep + int(sg * 100))
            record("null_eval", ct, 0.0, sg, rep,
                   evaluate(sA, tA, sB, tB, add_noise(HAva, sg, rng2), add_noise(HBva, sg, rng2),
                            R, K, args.tau_seed, args.tau_transfer, dev))

    print("\n########## NULL_FULL sweep (c fixed, noise degrades dictionaries too) ##########", flush=True)
    for rep in range(args.reps):
        for sg in sigmas:
            rng = np.random.default_rng(4000 + 97 * rep + int(sg * 100))
            HAtr, HBtr, HAva, HBva, R, ct = build_pair(Ztr, Zva, D, args.c_fixed, sg, rng)
            HAva_n, HBva_n = add_noise(HAva, sg, rng), add_noise(HBva, sg, rng)
            sA, tA, sB, tB = train_models(HAtr, HBtr, m, K, args.sae_steps, args.lr, args.seeds, dev)
            record("null_full", ct, sg, sg, rep,
                   evaluate(sA, tA, sB, tB, HAva_n, HBva_n, R, K, args.tau_seed, args.tau_transfer, dev))

    fp = os.path.join(args.out, f"planted_{args.model}_K{K}.csv")
    cols = ["sweep", "c_true", "sigma_train", "sigma_eval", "rep", "act_seedfloor", "dec_seedfloor",
            "contain_seedfloor", "act_transfer", "wt_transfer_cos", "wt_transfer_frac", "wt_transfer_contain"]
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {fp}", flush=True)

    def sub(s):
        return [r for r in rows if r["sweep"] == s]
    g = lambda rs, k: [r[k] for r in rs]

    sig = sub("signal")
    print("\n===== SIGNAL: can the diagnostics DETECT planted true transfer? =====")
    print(f"  r(c_true, act_transfer)        = {pearson(g(sig,'c_true'), g(sig,'act_transfer')):+.3f}")
    print(f"  r(c_true, wt_transfer_frac)    = {pearson(g(sig,'c_true'), g(sig,'wt_transfer_frac')):+.3f}  <- key")
    print(f"  r(c_true, wt_transfer_cos)     = {pearson(g(sig,'c_true'), g(sig,'wt_transfer_cos')):+.3f}")
    print(f"  r(c_true, wt_transfer_contain) = {pearson(g(sig,'c_true'), g(sig,'wt_transfer_contain')):+.3f}")
    print("  READ: high => weight-space SENSITIVE to real correspondence => its null on real data is")
    print("        meaningful. Near zero => diagnostic is BLIND, R3 is right, DROP the weight-space evidence.")

    for name in ("null_eval", "null_full"):
        rs = sub(name)
        if not rs:
            continue
        print(f"\n===== {name.upper()}: true transfer CONSTANT (c={args.c_fixed}); any correlation is SPURIOUS =====")
        print(f"  r(act_seedfloor,     act_transfer) = {pearson(g(rs,'act_seedfloor'),     g(rs,'act_transfer')):+.3f}  <- shared estimator")
        print(f"  r(dec_seedfloor,     act_transfer) = {pearson(g(rs,'dec_seedfloor'),     g(rs,'act_transfer')):+.3f}")
        print(f"  r(contain_seedfloor, act_transfer) = {pearson(g(rs,'contain_seedfloor'), g(rs,'act_transfer')):+.3f}")
        wt = np.array(g(rs, "wt_transfer_frac"), float)
        print(f"  wt_transfer_frac across conditions: mean={wt.mean():.3f} sd={wt.std():.3f} (true transfer never changed)")
    print()


if __name__ == "__main__":
    main()
