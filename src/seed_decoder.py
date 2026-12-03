"""INDEPENDENT reproducibility: decoder-direction cosine seed floor (image-free)."""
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


def match_cos(Da, Db, tau):
    S = np.abs(Da @ Db.T)
    if _HS:
        r, c = linear_sum_assignment(-S); m = S[r, c]
    else:
        S = S.copy(); vals = []
        for _ in range(min(S.shape)):
            i, j = divmod(int(np.argmax(S)), S.shape[1]); vals.append(S[i, j]); S[i, :] = -1; S[:, j] = -1
        m = np.array(vals)
    return float(m.mean()), float((m > tau).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--out", default="results/seed_decoder.csv")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, width = args.K, args.width_mult * args.K
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    if not _HS:
        print("WARNING: scipy missing -> greedy decoder matching", flush=True)
    print(f"acts={args.acts_dir} rho={args.rho} K={K} seeds={args.seeds} | models={keys}", flush=True)
    rows = []
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        saes, codes, alive = [], [], []
        for s in range(args.seeds):
            sae, st = A.train_sae(tH, width, K, args.sae_steps, 1e-3, s, dev)
            F = A.encode_sae(sae, st, vH, dev)
            saes.append(sae); codes.append(F); alive.append(top_alive(F, K))
        dec_cos, dec_frac, corr_fl = [], [], []
        for i in range(len(saes)):
            for j in range(i + 1, len(saes)):
                Di, Dj = decoder_dirs(saes[i])[alive[i]], decoder_dirs(saes[j])[alive[j]]
                mc, mf = match_cos(Di, Dj, args.tau)
                dec_cos.append(mc); dec_frac.append(mf)
                corr_fl.append(fas(codes[i][:, alive[i]], codes[j][:, alive[j]], args.tau, "hungarian"))
        fam = "CLIP" if k in A.CLIP else "DINO"
        rows.append({"model": k, "family": fam,
                     "decoder_cos": round(float(np.mean(dec_cos)), 4),
                     "decoder_frac": round(float(np.mean(dec_frac)), 4),
                     "corr_seedfloor": round(float(np.mean(corr_fl)), 4),
                     "n_pairs": len(dec_cos)})
        print(f"  {k:12s} decoder_cos={np.mean(dec_cos):.3f} decoder_frac(>{args.tau})="
              f"{np.mean(dec_frac):.3f}  corr_floor={np.mean(corr_fl):.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "family", "decoder_cos", "decoder_frac",
                                          "corr_seedfloor", "n_pairs"])
        w.writeheader(); w.writerows(rows)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
