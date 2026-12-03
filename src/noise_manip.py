#!/usr/bin/env python
"""Real-data reliability manipulation: add noise, watch seed floor AND transfer fall together."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
PAIRS = [("clip_b16","clip_l14"),("clip_h14","clip_g14"),("dino_b","dino_l")]
def add_noise(H, sigma, rng):
    if sigma <= 0: return H
    sd = H.std(0, keepdims=True) + 1e-6
    return (H + rng.standard_normal(H.shape).astype(H.dtype)*(sigma*sd)).astype(np.float32)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations"); ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5"); ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8); ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--sigmas", default="0,0.5,1,2,4")
    ap.add_argument("--n-train", type=int, default=12000); ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_noise")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; K, width = args.K, args.width_mult*args.K
    sigmas = [float(x) for x in args.sigmas.split(",")]; os.makedirs(args.out, exist_ok=True)
    have = lambda k: os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))
    pairs = [(a, b) for (a, b) in PAIRS if have(a) and have(b)]
    print(f"corpus={args.corpus} sigmas={sigmas} | pairs={pairs}", flush=True); rows = []
    for (a, b) in pairs:
        vA, tA = A.load_split(args.acts_dir, a, args.rho); vB, tB = A.load_split(args.acts_dir, b, args.rho)
        vA, tA, vB, tB = vA[:args.n_val], tA[:args.n_train], vB[:args.n_val], tB[:args.n_train]
        for sig in sigmas:
            rng = np.random.default_rng(7)
            tA_n, vA_n = add_noise(tA, sig, rng), add_noise(vA, sig, rng)
            tB_n, vB_n = add_noise(tB, sig, rng), add_noise(vB, sig, rng); codes = []
            for s in range(args.seeds):
                sae, st = A.train_sae(tA_n, width, K, args.sae_steps, args.lr, s, dev); codes.append(A.encode_sae(sae, st, vA_n, dev))
            floors = [A.matched_fraction(codes[i], codes[j], K, args.tau) for i in range(len(codes)) for j in range(i+1, len(codes))]
            saeB, stB = A.train_sae(tB_n, width, K, args.sae_steps, args.lr, 0, dev); cB = A.encode_sae(saeB, stB, vB_n, dev)
            transfer = A.matched_fraction(codes[0], cB, K, args.tau)
            rows.append({"corpus": args.corpus, "pair": f"{a}->{b}", "sigma": sig,
                         "seedfloor": round(float(np.mean(floors)),4), "transfer": round(float(transfer),4)})
            print(f"  {a}->{b} sigma={sig:<4} seedfloor={rows[-1]['seedfloor']:.3f} transfer={rows[-1]['transfer']:.3f}", flush=True)
    fp = os.path.join(args.out, f"noise_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["corpus","pair","sigma","seedfloor","transfer"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {fp}", flush=True)
if __name__ == "__main__":
    main()
