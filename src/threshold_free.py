#!/usr/bin/env python
"""P3 threshold-free: recompute seed floor and transfer as mean best-match |corr| and AUC over tau (weight decoder cosine already tau-free), to show the coupling is not a tau artifact."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from independent_estimators import decoder_dirs, match_cos
ADJ = [("clip_b16","clip_l14"),("clip_l14","clip_h14"),("clip_h14","clip_g14"),("clip_g14","clip_bigg14"),("dino_s","dino_b"),("dino_b","dino_l"),("dino_l","dino_g")]
def best_match(FA, FB, iaA, iaB):
    a = A._colnorm(FA[:, iaA]); b = A._colnorm(FB[:, iaB]); return np.abs(a.T @ b).max(1)
def summarize(best, taus): return float(best.mean()), float(np.mean([(best > t).mean() for t in taus]))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations"); ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5"); ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8); ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000); ap.add_argument("--out", default="results_thrfree")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; K = args.K
    taus = np.round(np.arange(0.0, 1.0001, 0.05), 3); os.makedirs(args.out, exist_ok=True)
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} K={K} | {keys}", flush=True); codes_by, alive_by, dec_by = {}, {}, {}
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho); vH, tH = vH[:args.n_val], tH[:args.n_train]
        cs, al, saes = [], [], []
        for s in range(args.seeds):
            sae, st = A.train_sae(tH, args.width_mult*K, K, args.sae_steps, args.lr, s, dev)
            F = A.encode_sae(sae, st, vH, dev); cs.append(F); al.append(top_alive(F, K)); saes.append(sae)
        codes_by[k] = cs; alive_by[k] = al
        dcos = [match_cos(decoder_dirs(saes[i])[al[i]], decoder_dirs(saes[j])[al[j]]) for i in range(len(saes)) for j in range(i+1, len(saes))]
        dec_by[k] = float(np.mean(dcos)); print(f"  fit {k}", flush=True)
    rows = []
    for k in keys:
        cs, al = codes_by[k], alive_by[k]; mb, au, fas = [], [], []
        for i in range(len(cs)):
            for j in range(i+1, len(cs)):
                best = best_match(cs[i], cs[j], al[i], al[j]); m, a = summarize(best, taus)
                mb.append(m); au.append(a); fas.append(float((best > args.tau).mean()))
        b = dict(ADJ).get(k)
        row = {"corpus": args.corpus, "model": k, "sf_fas": round(float(np.mean(fas)),4),
               "sf_meanbest": round(float(np.mean(mb)),4), "sf_auc": round(float(np.mean(au)),4),
               "decoder_cos": round(dec_by[k],4), "tr_fas": "", "tr_meanbest": "", "tr_auc": ""}
        if b in codes_by:
            best = best_match(cs[0], codes_by[b][0], al[0], alive_by[b][0]); m, a = summarize(best, taus)
            row["tr_fas"] = round(float((best > args.tau).mean()),4); row["tr_meanbest"] = round(m,4); row["tr_auc"] = round(a,4)
        rows.append(row); print(f"  {k:12s} sf_meanbest={row['sf_meanbest']} sf_auc={row['sf_auc']} tr_meanbest={row['tr_meanbest']}", flush=True)
    fp = os.path.join(args.out, f"thrfree_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["corpus","model","sf_fas","sf_meanbest","sf_auc","decoder_cos","tr_fas","tr_meanbest","tr_auc"]); w.writeheader(); w.writerows(rows)
    print(f"wrote {fp}", flush=True)
if __name__ == "__main__":
    main()
