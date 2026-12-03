#!/usr/bin/env python
"""Robustness grid + deconfounding covariates for the coupling paper (one corpus per run).

Answers the two top reviewer asks in a single job:
  (1) ROBUSTNESS: the three reproducibility measures (corr seed floor, firing Jaccard, decoder
      cosine) and cross-scale transfer, at EVERY K in {16,64,128,256} and a tau sweep.
  (2) DECONFOUNDING: per (model,K) reliability proxies -- effective rank (participation ratio),
      mean activation variance, reconstruction EV, alive-feature count, mean firing rate.
"""
from __future__ import annotations
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from repro_firing import decoder_match, firing_jaccard

ADJ = [("clip_b16", "clip_l14"), ("clip_l14", "clip_h14"), ("clip_h14", "clip_g14"),
       ("clip_g14", "clip_bigg14"), ("dino_s", "dino_b"), ("dino_b", "dino_l"), ("dino_l", "dino_g")]


def part_ratio(H):
    Hc = H - H.mean(0)
    s = np.linalg.svd(Hc, full_matrices=False, compute_uv=False).astype(np.float64)
    lam = s ** 2
    return float((lam.sum() ** 2) / ((lam ** 2).sum() + 1e-12))


def ev_recon(sae, stats, H, dev):
    mu, sd = stats
    with torch.no_grad():
        X = (torch.tensor(H, dtype=torch.float32, device=dev) - mu) / sd
        Xhat = sae(X)
        num = ((X - Xhat) ** 2).sum().item()
        den = ((X - X.mean(0)) ** 2).sum().item()
    return 1.0 - num / max(den, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--Ks", default="16,64,128,256")
    ap.add_argument("--taus", default="0.3,0.4,0.5,0.6,0.7")
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_robust")
    args = ap.parse_args()
    Ks = [int(x) for x in args.Ks.split(",")]
    taus = [float(x) for x in args.taus.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    keys = [k for k in A.CLIP + A.DINO
            if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} dir={args.acts_dir} dev={dev} Ks={Ks} taus={taus} | models={keys}",
          flush=True)

    repro = {}
    code0 = {}
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        vH, tH = vH[:args.n_val], tH[:args.n_train]
        pr = part_ratio(vH)
        var_mean = float(vH.var(0).mean())
        for K in Ks:
            saes, codes, alive = [], [], []
            st0 = None
            for s in range(args.seeds):
                sae, st = A.train_sae(tH, args.width_mult * K, K, args.sae_steps, args.lr, s, dev)
                F = A.encode_sae(sae, st, vH, dev)
                saes.append(sae); codes.append(F); alive.append(top_alive(F, K))
                if s == 0:
                    st0 = st
            corr = {t: [] for t in taus}
            firing, decoder = [], []
            for i in range(len(saes)):
                for j in range(i + 1, len(saes)):
                    for t in taus:
                        corr[t].append(A.matched_fraction(codes[i][:, alive[i]], codes[j][:, alive[j]], K, t))
                    firing.append(firing_jaccard(codes[i], codes[j], alive[i], alive[j]))
                    decoder.append(decoder_match(saes[i], saes[j], alive[i], alive[j]))
            a0 = alive[0]
            firing_rate = float((codes[0][:, a0] > 0).mean())
            ev = ev_recon(saes[0], st0, vH, dev)
            repro[(k, K)] = {
                "corr": {t: float(np.mean(corr[t])) for t in taus},
                "firing_jaccard": float(np.mean(firing)),
                "decoder_cos": float(np.mean(decoder)),
                "PR": pr, "var": var_mean, "alive": int(len(a0)),
                "firing_rate": firing_rate, "EV": ev,
            }
            code0[(k, K)] = codes[0].astype(np.float16)
            print(f"  {k:12s} K={K:3d} corr(0.5)={repro[(k,K)]['corr'].get(0.5, float('nan')):.3f} "
                  f"firing={repro[(k,K)]['firing_jaccard']:.3f} decoder={repro[(k,K)]['decoder_cos']:.3f} "
                  f"PR={pr:.1f} EV={ev:.3f}", flush=True)

    transfer = {}
    for (a, b) in ADJ:
        for K in Ks:
            if (a, K) in code0 and (b, K) in code0:
                Fa = code0[(a, K)].astype(np.float32)
                Fb = code0[(b, K)].astype(np.float32)
                for t in taus:
                    transfer[(a, K, t)] = A.matched_fraction(Fa, Fb, K, t)

    fp = os.path.join(args.out, f"robust_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["corpus", "model", "K", "tau", "corr_seedfloor", "transfer",
                    "firing_jaccard", "decoder_cos", "PR", "var", "alive", "firing_rate", "EV"])
        for (k, K), d in repro.items():
            for t in taus:
                tr = transfer.get((k, K, t), "")
                w.writerow([args.corpus, k, K, t, round(d["corr"][t], 4),
                            (round(tr, 4) if tr != "" else ""),
                            round(d["firing_jaccard"], 4), round(d["decoder_cos"], 4),
                            round(d["PR"], 2), round(d["var"], 4), d["alive"],
                            round(d["firing_rate"], 4), round(d["EV"], 4)])
    print(f"wrote {fp}", flush=True)
    print("NEXT: combine per-corpus CSVs; tabulate Table-2 at each K/tau; partial-correlate "
          "transfer vs corr_seedfloor controlling for PR/EV/firing_rate/var/alive vs decoder_cos.",
          flush=True)


if __name__ == "__main__":
    main()
