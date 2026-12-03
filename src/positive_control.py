#!/usr/bin/env python
"""P2 positive control: plant a known correspondence (permute + noise sigma), check activation and weight diagnostics recover it (~1 at sigma=0) and hit chance for a scramble."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from independent_estimators import decoder_dirs, match_cos, subspace_overlap
def _unit(W): return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations"); ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5"); ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8); ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--sigmas", default="0,0.25,0.5,1.0,2.0")
    ap.add_argument("--n-train", type=int, default=12000); ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_poscontrol")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; K = args.K
    sigmas = [float(x) for x in args.sigmas.split(",")]; os.makedirs(args.out, exist_ok=True)
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} K={K} sigmas={sigmas} scramble | {keys}", flush=True); rows = []
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho); vH, tH = vH[:args.n_val], tH[:args.n_train]
        sae, st = A.train_sae(tH, args.width_mult*K, K, args.sae_steps, args.lr, 0, dev)
        F = A.encode_sae(sae, st, vH, dev); alive = top_alive(F, K)
        Fa = F[:, alive]; D = decoder_dirs(sae)[alive]; d = D.shape[1]; rng = np.random.default_rng(0)
        for sig in sigmas + [np.inf]:
            perm = rng.permutation(len(alive))
            if np.isinf(sig):
                D2 = _unit(rng.standard_normal((len(alive), d))); F2 = rng.standard_normal(Fa.shape).astype(np.float32); tag = "scramble"
            else:
                D2 = _unit(D[perm] + sig*np.std(D)*rng.standard_normal((len(alive), d)))
                F2 = (Fa[:, perm] + sig*Fa.std()*rng.standard_normal(Fa.shape)).astype(np.float32); tag = f"{sig:g}"
            act = A.matched_fraction(Fa, F2, K, args.tau); dec = match_cos(D, D2); sub = subspace_overlap(D, D2)
            rows.append({"corpus": args.corpus, "model": k, "sigma": tag, "act_recover": round(float(act),4),
                         "decoder_recover": round(float(dec),4), "subspace_recover": round(float(sub),4)})
            print(f"  {k:12s} sigma={tag:9s} act={act:.3f} decoder={dec:.3f} subspace={sub:.3f}", flush=True)
    fp = os.path.join(args.out, f"poscontrol_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["corpus","model","sigma","act_recover","decoder_recover","subspace_recover"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {fp}", flush=True)
if __name__ == "__main__":
    main()
