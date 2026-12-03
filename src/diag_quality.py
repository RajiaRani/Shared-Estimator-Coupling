#!/usr/bin/env python
"""SAE training-quality diagnostics (per model, at 2000 and 8000 steps)."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
def ev_recon(sae, stats, H, dev):
    mu, sd = stats
    with torch.no_grad():
        X = (torch.tensor(H, dtype=torch.float32, device=dev) - mu) / sd; Xhat = sae(X)
        return 1.0 - ((X-Xhat)**2).sum().item()/max(((X-X.mean(0))**2).sum().item(), 1e-9)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations"); ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5"); ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8); ap.add_argument("--steps-list", default="2000,8000")
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000); ap.add_argument("--out", default="results_quality")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; K, width = args.K, args.width_mult*args.K
    steps_list = [int(x) for x in args.steps_list.split(",")]; os.makedirs(args.out, exist_ok=True)
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} width={width} steps={steps_list} | {keys}", flush=True); rows = []
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho); vH, tH = vH[:args.n_val], tH[:args.n_train]
        for steps in steps_list:
            saes, codes, alive, evs = [], [], [], []
            for s in range(args.seeds):
                sae, st = A.train_sae(tH, width, K, steps, args.lr, s, dev); F = A.encode_sae(sae, st, vH, dev)
                saes.append(sae); codes.append(F); alive.append(top_alive(F, K)); evs.append(ev_recon(sae, st, vH, dev))
            floors = [A.matched_fraction(codes[i][:, alive[i]], codes[j][:, alive[j]], K, args.tau)
                      for i in range(len(saes)) for j in range(i+1, len(saes))]
            a0 = alive[0]; alive_total = int((np.abs(codes[0])>1e-6).mean(0).astype(bool).sum())
            rows.append({"corpus": args.corpus, "model": k, "steps": steps, "EV": round(float(np.mean(evs)),4),
                         "alive_topK": len(a0), "alive_total": alive_total, "dead": width-alive_total,
                         "sparsity_K_over_width": round(K/width,4),
                         "firing_rate": round(float((codes[0][:, a0]>0).mean()),4),
                         "seedfloor_mean": round(float(np.mean(floors)),4), "seedfloor_std": round(float(np.std(floors)),4)})
            print(f"  {k:12s} steps={steps:5d} EV={rows[-1]['EV']:.3f} alive={alive_total}/{width} floor={rows[-1]['seedfloor_mean']:.3f}", flush=True)
    fp = os.path.join(args.out, f"quality_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {fp}", flush=True)
if __name__ == "__main__":
    main()
