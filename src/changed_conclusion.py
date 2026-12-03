#!/usr/bin/env python
"""Q7 -- changed conclusion: the cross-model activation matched-fraction read as SAE 'universality'
is reached by a NO-LEARNING null, so it does not identify learned universal features (non-identifying)."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive

ADJ = [("clip_b16", "clip_l14"), ("clip_l14", "clip_h14"), ("clip_h14", "clip_g14"),
       ("clip_g14", "clip_bigg14"), ("dino_s", "dino_b"), ("dino_b", "dino_l"), ("dino_l", "dino_g")]


def cross_model_fas(dir_, a, b, rho, K, m, steps, lr, dev, n_train, n_val, tau):
    """Cross-model activation matched fraction (the 'universality' metric). Width-agnostic (operates on codes)."""
    pa, pb = os.path.join(dir_, f"acts_{a}.npz"), os.path.join(dir_, f"acts_{b}.npz")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return None
    vA, tA = A.load_split(dir_, a, rho)
    vB, tB = A.load_split(dir_, b, rho)
    vA, tA, vB, tB = vA[:n_val], tA[:n_train], vB[:n_val], tB[:n_train]
    sA, stA = A.train_sae(tA, m, K, steps, lr, 0, dev)
    sB, stB = A.train_sae(tB, m, K, steps, lr, 0, dev)
    FA, FB = A.encode_sae(sA, stA, vA, dev), A.encode_sae(sB, stB, vB, dev)
    alA, alB = top_alive(FA, K), top_alive(FB, K)
    return float(A.matched_fraction(FA[:, alA], FB[:, alB], K, tau))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained-dir", default="activations")
    ap.add_argument("--rand-dir", default="activations_rand")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_q7")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, m = args.K, args.width_mult * args.K
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for a, b in ADJ:
        ft = cross_model_fas(args.trained_dir, a, b, args.rho, K, m, args.sae_steps, args.lr, dev, args.n_train, args.n_val, args.tau)
        if ft is None:
            continue
        fr = cross_model_fas(args.rand_dir, a, b, args.rho, K, m, args.sae_steps, args.lr, dev, args.n_train, args.n_val, args.tau)
        fr = fr if fr is not None else float("nan")
        rows.append({"corpus": args.corpus, "pair": f"{a}->{b}",
                     "univ_activation_trained": round(ft, 4), "univ_activation_randinit": round(fr, 4)})
        print(f"  {a}->{b:11s} universality-FAS trained={ft:.3f} | no-learning null (rand-init)={fr:.3f}", flush=True)
    fp = os.path.join(args.out, f"q7_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["corpus", "pair", "univ_activation_trained", "univ_activation_randinit"])
        w.writeheader(); w.writerows(rows)
    if rows:
        ta = float(np.mean([r["univ_activation_trained"] for r in rows]))
        rda = float(np.nanmean([r["univ_activation_randinit"] for r in rows]))
        print(f"\n===== CHANGED CONCLUSION ({args.corpus}, n={len(rows)} adjacent pairs) =====")
        print(f"  published 'universality' metric (activation matched-fraction, TRAINED): {ta:.3f}")
        print(f"  SAME metric on a NO-LEARNING null (RANDOM-INIT ViTs):                   {rda:.3f}")
        print("  READ: if the no-learning null >= the trained value, a high activation matched-fraction does")
        print("        NOT identify learned universal features -> the published-style 'universality' conclusion")
        print("        is not supported by same-estimator evidence. (Metric non-identifying; NOT a claim that")
        print("        transfer is architectural.)")
    print(f"wrote {fp}", flush=True)


if __name__ == "__main__":
    main()
