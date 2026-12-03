#!/usr/bin/env python
"""Independent FUNCTIONAL diagnostic: class/label-enrichment agreement."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from repro_firing import hungarian_mean
import extract_real as E
from labels import recover_val_labels

ADJ = [("clip_b16","clip_l14"),("clip_l14","clip_h14"),("clip_h14","clip_g14"),
       ("clip_g14","clip_bigg14"),("dino_s","dino_b"),("dino_b","dino_l"),("dino_l","dino_g")]


def class_signature(F, y, C):
    K = F.shape[1]
    S = np.zeros((K, C), np.float32)
    for c in range(C):
        m = (y == c)
        if m.any():
            S[:, c] = F[m].mean(0)
    S = S - S.mean(1, keepdims=True)
    S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-8)
    return S


def match_sig(Sa, Sb):
    return hungarian_mean(np.abs(Sa @ Sb.T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_classenrich")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K = args.K
    os.makedirs(args.out, exist_ok=True)
    cfg = E.load_cfg(args.config)
    labels_full = recover_val_labels(cfg, int(cfg.get("n_match", args.n_val)))
    y_all = labels_full[:args.n_val]
    C = int(y_all.max()) + 1
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} K={K} classes={C} n_val={len(y_all)} | models={keys}", flush=True)

    data, sig0, code0 = {}, {}, {}
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        vH, tH = vH[:args.n_val], tH[:args.n_train]
        yk = y_all[:vH.shape[0]]
        saes, codes, alive, sigs = [], [], [], []
        for s in range(args.seeds):
            sae, st = A.train_sae(tH, args.width_mult * K, K, args.sae_steps, args.lr, s, dev)
            F = A.encode_sae(sae, st, vH, dev)
            al = top_alive(F, K)
            saes.append(sae); codes.append(F); alive.append(al)
            sigs.append(class_signature(F[:, al], yk, C))
        corr, cen = [], []
        for i in range(len(saes)):
            for j in range(i + 1, len(saes)):
                corr.append(A.matched_fraction(codes[i][:, alive[i]], codes[j][:, alive[j]], K, args.tau))
                cen.append(match_sig(sigs[i], sigs[j]))
        data[k] = {"corr_seedfloor": float(np.mean(corr)),
                   "class_enrich_seedfloor": float(np.mean(cen))}
        sig0[k] = sigs[0]; code0[k] = codes[0].astype(np.float16)
        print(f"  {k:12s} corr_sf={data[k]['corr_seedfloor']:.3f} "
              f"classenrich_sf={data[k]['class_enrich_seedfloor']:.3f}", flush=True)

    for (a, b) in ADJ:
        if a in code0 and b in code0:
            data[a]["transfer"] = A.matched_fraction(code0[a].astype(np.float32),
                                                     code0[b].astype(np.float32), K, args.tau)
            data[a]["class_enrich_transfer"] = match_sig(sig0[a], sig0[b])

    fp = os.path.join(args.out, f"classenrich_{args.corpus}.csv")
    cols = ["corpus", "model", "corr_seedfloor", "class_enrich_seedfloor", "transfer", "class_enrich_transfer"]
    with open(fp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for k, d in data.items():
            w.writerow([args.corpus, k] + [round(d.get(c, ""), 4) if isinstance(d.get(c, ""), float) else ""
                                           for c in cols[2:]])
    print(f"wrote {fp}", flush=True)


if __name__ == "__main__":
    main()
