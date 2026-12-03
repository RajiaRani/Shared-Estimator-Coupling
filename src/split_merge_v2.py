#!/usr/bin/env python
"""Split/merge control v2 -- FIXED metrics."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from independent_estimators import decoder_dirs, subspace_overlap


def unit(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8)


def rand_orth(V, rng):
    U = rng.standard_normal(V.shape).astype(np.float32)
    U -= np.sum(U * V, axis=1, keepdims=True) * V
    return unit(U)


def abscorr(P, C):
    p = P - P.mean(0); c = C - C.mean(0)
    p = p / (np.linalg.norm(p, axis=0, keepdims=True) + 1e-8)
    c = c / (np.linalg.norm(c, axis=0, keepdims=True) + 1e-8)
    return np.abs(p.T @ c)


def best_to_true(sim, true):
    return float(np.mean([sim[j, list(true[j])].max() for j in range(sim.shape[0])]))


def containment(Dp, Dc):
    Q, _ = np.linalg.qr(unit(Dc).T)
    P = unit(Dp)
    cap = np.sum((P @ Q) ** 2, axis=1)
    return float(np.clip(cap, 0.0, 1.0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--thetas-deg", default="0,30,45,60,75")
    ap.add_argument("--dir-noise", type=float, default=0.05)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_split2")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K = args.K
    thetas = [float(t) * np.pi / 180.0 for t in args.thetas_deg.split(",")]
    os.makedirs(args.out, exist_ok=True)
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} K={K} thetas(deg)={args.thetas_deg} | models={keys}", flush=True)

    rows = []
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        vH, tH = vH[:args.n_val], tH[:args.n_train]
        sae, st = A.train_sae(tH, args.width_mult * K, K, args.sae_steps, args.lr, 0, dev)
        F = A.encode_sae(sae, st, vH, dev)
        alive = top_alive(F, K)
        Fp = F[:, alive].astype(np.float32)
        Dp = unit(decoder_dirs(sae)[alive]).astype(np.float32)
        N, Kp = Fp.shape
        rng = np.random.default_rng(0)

        for th in thetas:
            Uo = rand_orth(Dp, rng)
            c1 = unit(np.cos(th) * Dp + np.sin(th) * Uo + args.dir_noise * rng.standard_normal(Dp.shape).astype(np.float32))
            c2 = unit(np.cos(th) * Dp - np.sin(th) * Uo + args.dir_noise * rng.standard_normal(Dp.shape).astype(np.float32))
            Dc = np.empty((2 * Kp, Dp.shape[1]), np.float32); Dc[0::2] = c1; Dc[1::2] = c2
            m = (rng.random((N, Kp)) < 0.5).astype(np.float32)
            Fc = np.empty((N, 2 * Kp), np.float32); Fc[:, 0::2] = Fp * m; Fc[:, 1::2] = Fp * (1 - m)
            true = {j: {2 * j, 2 * j + 1} for j in range(Kp)}
            r = {"corpus": args.corpus, "model": k, "perturb": "split", "theta_deg": round(th * 180 / np.pi, 1),
                 "act_bestcorr": round(best_to_true(abscorr(Fp, Fc), true), 4),
                 "decoder_cos_true": round(best_to_true(np.abs(Dp @ Dc.T), true), 4),
                 "subspace_contain": round(containment(Dp, Dc), 4),
                 "subspace_overlap_sym": round(float(subspace_overlap(Dp, Dc)), 4)}
            rows.append(r)
            print(f"  {k:12s} split th={th*180/np.pi:4.0f}  act={r['act_bestcorr']:.3f} "
                  f"dec_cos={r['decoder_cos_true']:.3f} contain={r['subspace_contain']:.3f} "
                  f"overlap_sym={r['subspace_overlap_sym']:.3f}", flush=True)

        pr = rng.permutation(Kp); a_i, b_i = pr[:Kp // 2], pr[Kp // 2:2 * (Kp // 2)]
        Fm = (Fp[:, a_i] + Fp[:, b_i]).astype(np.float32)
        Dm = unit(Dp[a_i] + Dp[b_i]).astype(np.float32)
        tm = {}
        for i in range(len(a_i)):
            tm.setdefault(int(a_i[i]), set()).add(i); tm.setdefault(int(b_i[i]), set()).add(i)
        par = sorted(tm); tmap = {n: tm[p] for n, p in enumerate(par)}
        rows.append({"corpus": args.corpus, "model": k, "perturb": "merge", "theta_deg": -1,
                     "act_bestcorr": round(best_to_true(abscorr(Fp[:, par], Fm), tmap), 4),
                     "decoder_cos_true": round(best_to_true(np.abs(unit(Dp[par]) @ Dm.T), tmap), 4),
                     "subspace_contain": round(containment(Dp, Dm), 4),
                     "subspace_overlap_sym": round(float(subspace_overlap(Dp, Dm)), 4)})

        Ds = unit(rng.standard_normal(Dp.shape).astype(np.float32))
        Fs = rng.standard_normal(Fp.shape).astype(np.float32)
        ts = {j: {j} for j in range(Kp)}
        rows.append({"corpus": args.corpus, "model": k, "perturb": "scramble", "theta_deg": -1,
                     "act_bestcorr": round(best_to_true(abscorr(Fp, Fs), ts), 4),
                     "decoder_cos_true": round(best_to_true(np.abs(Dp @ Ds.T), ts), 4),
                     "subspace_contain": round(containment(Dp, Ds), 4),
                     "subspace_overlap_sym": round(float(subspace_overlap(Dp, Ds)), 4)})

    fp = os.path.join(args.out, f"split2_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["corpus", "model", "perturb", "theta_deg", "act_bestcorr",
                                          "decoder_cos_true", "subspace_contain", "subspace_overlap_sym"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {fp}", flush=True)


if __name__ == "__main__":
    main()
