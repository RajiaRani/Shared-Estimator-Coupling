"""Second independent reproducibility measure: firing-set overlap (Jaccard)."""
import argparse, csv, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive, fas

try:
    from scipy.optimize import linear_sum_assignment
    _HS = True
except Exception:
    _HS = False


def decoder_dirs(sae):
    W = sae.dec.weight.detach().cpu().numpy().T
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)


def hungarian_mean(S):
    if _HS:
        r, c = linear_sum_assignment(-S); return float(S[r, c].mean())
    S = S.copy(); vals = []
    for _ in range(min(S.shape)):
        i, j = divmod(int(np.argmax(S)), S.shape[1]); vals.append(S[i, j]); S[i, :] = -1; S[:, j] = -1
    return float(np.mean(vals))


def decoder_match(sae_i, sae_j, ai, aj):
    Di, Dj = decoder_dirs(sae_i)[ai], decoder_dirs(sae_j)[aj]
    return hungarian_mean(np.abs(Di @ Dj.T))


def firing_jaccard(Fi, Fj, ai, aj):
    Bi = (Fi[:, ai] > 0).astype(np.float32)
    Bj = (Fj[:, aj] > 0).astype(np.float32)
    inter = Bi.T @ Bj
    si, sj = Bi.sum(0), Bj.sum(0)
    J = inter / (si[:, None] + sj[None, :] - inter + 1e-9)
    return hungarian_mean(J)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--out", default="results/repro_firing.csv")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, width = args.K, args.width_mult * args.K
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"acts={args.acts_dir} rho={args.rho} K={K} seeds={args.seeds} | models={keys}", flush=True)
    rows = []
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        saes, codes, alive = [], [], []
        for s in range(args.seeds):
            sae, st = A.train_sae(tH, width, K, args.sae_steps, 1e-3, s, dev)
            F = A.encode_sae(sae, st, vH, dev)
            saes.append(sae); codes.append(F); alive.append(top_alive(F, K))
        corr, dec, jac = [], [], []
        for i in range(len(saes)):
            for j in range(i + 1, len(saes)):
                corr.append(fas(codes[i][:, alive[i]], codes[j][:, alive[j]], args.tau, "hungarian"))
                dec.append(decoder_match(saes[i], saes[j], alive[i], alive[j]))
                jac.append(firing_jaccard(codes[i], codes[j], alive[i], alive[j]))
        fam = "CLIP" if k in A.CLIP else "DINO"
        rows.append({"model": k, "family": fam,
                     "corr_seedfloor": round(float(np.mean(corr)), 4),
                     "decoder_cos": round(float(np.mean(dec)), 4),
                     "firing_jaccard": round(float(np.mean(jac)), 4)})
        print(f"  {k:12s} corr={np.mean(corr):.3f}  decoder_cos={np.mean(dec):.3f}  "
              f"firing_jaccard={np.mean(jac):.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "family", "corr_seedfloor", "decoder_cos", "firing_jaccard"])
        w.writeheader(); w.writerows(rows)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
