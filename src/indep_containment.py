#!/usr/bin/env python
"""DECISIVE test: is the weight-space null a SPLIT artifact? Adds split-robust decoder_contain."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from repro_firing import hungarian_mean

ADJ = [("clip_b16", "clip_l14"), ("clip_l14", "clip_h14"), ("clip_h14", "clip_g14"),
       ("clip_g14", "clip_bigg14"), ("dino_s", "dino_b"), ("dino_b", "dino_l"), ("dino_l", "dino_g")]


def _unit(W):
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)


def decoder_dirs(sae):
    return _unit(sae.dec.weight.detach().cpu().numpy().T)


def subspace_overlap(Da, Db):
    Qa, _ = np.linalg.qr(Da.T)
    Qb, _ = np.linalg.qr(Db.T)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.clip(s, 0.0, 1.0).mean())


def subspace_contain(Da, Db):
    Qa, _ = np.linalg.qr(Da.T)
    Qb, _ = np.linalg.qr(Db.T)
    ca = float(np.mean(np.sum((Da @ Qb) ** 2, axis=1)))
    cb = float(np.mean(np.sum((Db @ Qa) ** 2, axis=1)))
    return 0.5 * (ca + cb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_contain")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K = args.K
    os.makedirs(args.out, exist_ok=True)
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} dir={args.acts_dir} dev={dev} K={K} | models={keys}", flush=True)

    data, code0 = {}, {}
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        vH, tH = vH[:args.n_val], tH[:args.n_train]
        saes, codes, alive = [], [], []
        for s in range(args.seeds):
            sae, st = A.train_sae(tH, args.width_mult * K, K, args.sae_steps, args.lr, s, dev)
            F = A.encode_sae(sae, st, vH, dev)
            saes.append(sae); codes.append(F); alive.append(top_alive(F, K))
        corr, dcos, dsub, dcon = [], [], [], []
        for i in range(len(saes)):
            for j in range(i + 1, len(saes)):
                ai, aj = alive[i], alive[j]
                corr.append(A.matched_fraction(codes[i][:, ai], codes[j][:, aj], K, args.tau))
                Di, Dj = decoder_dirs(saes[i])[ai], decoder_dirs(saes[j])[aj]
                dcos.append(hungarian_mean(np.abs(Di @ Dj.T)))
                dsub.append(subspace_overlap(Di, Dj))
                dcon.append(subspace_contain(Di, Dj))
        data[k] = {"corr_seedfloor": float(np.mean(corr)), "decoder_cos": float(np.mean(dcos)),
                   "decoder_subspace": float(np.mean(dsub)), "decoder_contain": float(np.mean(dcon))}
        code0[k] = codes[0].astype(np.float16)
        print(f"  {k:12s} corr={data[k]['corr_seedfloor']:.3f} dcos={data[k]['decoder_cos']:.3f} "
              f"dsub={data[k]['decoder_subspace']:.3f} dcontain={data[k]['decoder_contain']:.3f}", flush=True)

    for (a, b) in ADJ:
        if a in code0 and b in code0:
            data[a]["transfer"] = A.matched_fraction(code0[a].astype(np.float32),
                                                     code0[b].astype(np.float32), K, args.tau)

    fp = os.path.join(args.out, f"contain_{args.corpus}.csv")
    cols = ["corpus", "model", "corr_seedfloor", "decoder_cos", "decoder_subspace",
            "decoder_contain", "transfer"]
    with open(fp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for k, d in data.items():
            w.writerow([args.corpus, k] + [round(d.get(c, ""), 4) if isinstance(d.get(c, ""), float) else ""
                                           for c in cols[2:]])
    print(f"wrote {fp}", flush=True)


if __name__ == "__main__":
    main()
