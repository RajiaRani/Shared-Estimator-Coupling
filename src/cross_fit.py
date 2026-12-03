#!/usr/bin/env python
"""Cross-fitted / disjoint-image coupling test: reproducibility on split A, transfer on split B."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
ADJ = [("clip_b16","clip_l14"),("clip_l14","clip_h14"),("clip_h14","clip_g14"),
       ("clip_g14","clip_bigg14"),("dino_s","dino_b"),("dino_b","dino_l"),("dino_l","dino_g")]
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations"); ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5"); ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8); ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--n-train", type=int, default=12000); ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_crossfit")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; K = args.K
    os.makedirs(args.out, exist_ok=True)
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} K={K} splits={args.splits} | {keys}", flush=True)
    codes_by = {}
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho); vH, tH = vH[:args.n_val], tH[:args.n_train]
        cs = []
        for s in range(args.seeds):
            sae, st = A.train_sae(tH, args.width_mult*K, K, args.sae_steps, args.lr, s, dev)
            cs.append(A.encode_sae(sae, st, vH, dev))
        codes_by[k] = cs; print(f"  encoded {k}", flush=True)
    N = min(len(codes_by[keys[0]][0]), args.n_val); rows = []
    for k in keys:
        b = dict(ADJ).get(k); cs = codes_by[k]; sfA, sfB, trA, trB = [], [], [], []
        for r in range(args.splits):
            rng = np.random.default_rng(100+r); perm = rng.permutation(N)
            Aidx, Bidx = perm[:N//2], perm[N//2:]; fa, fb = [], []
            for i in range(len(cs)):
                for j in range(i+1, len(cs)):
                    fa.append(A.matched_fraction(cs[i][Aidx], cs[j][Aidx], K, args.tau))
                    fb.append(A.matched_fraction(cs[i][Bidx], cs[j][Bidx], K, args.tau))
            sfA.append(np.mean(fa)); sfB.append(np.mean(fb))
            if b in codes_by:
                ca, cb = cs[0], codes_by[b][0]
                trA.append(A.matched_fraction(ca[Aidx], cb[Aidx], K, args.tau))
                trB.append(A.matched_fraction(ca[Bidx], cb[Bidx], K, args.tau))
        row = {"corpus": args.corpus, "model": k, "sf_A": round(float(np.mean(sfA)),4),
               "sf_B": round(float(np.mean(sfB)),4),
               "tr_A": round(float(np.mean(trA)),4) if trA else "",
               "tr_B": round(float(np.mean(trB)),4) if trB else ""}
        rows.append(row); print(f"  {k:12s} sf_A={row['sf_A']} sf_B={row['sf_B']} tr_A={row['tr_A']} tr_B={row['tr_B']}", flush=True)
    fp = os.path.join(args.out, f"crossfit_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["corpus","model","sf_A","sf_B","tr_A","tr_B"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {fp}", flush=True)
if __name__ == "__main__":
    main()
