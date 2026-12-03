"""Reconstruction EV for all 9 models -> test 'reconstruction predicts nothing' across ALL
observations (not the n=3 subset), by pairing EV with reproducibility and transfer."""
import argparse, csv, os
import numpy as np, torch
import analyze_real as A

def recon_ev(sae, stats, H, dev):
    mu, sd = stats
    with torch.no_grad():
        X = (torch.tensor(H, dtype=torch.float32, device=dev) - mu) / sd
        Xh = sae(X)
        return 1.0 - float(((X - Xh) ** 2).sum() / ((X ** 2).sum() + 1e-9))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--out", default="results/ev_all.csv")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, width = args.K, args.width_mult * args.K
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    rows = []
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        sae, st = A.train_sae(tH, width, K, args.sae_steps, 1e-3, 0, dev)
        ev = recon_ev(sae, st, vH, dev)
        fam = "CLIP" if k in A.CLIP else "DINO"
        rows.append({"model": k, "family": fam, "EV": round(ev, 4)})
        print(f"  {k:12s} EV={ev:.4f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "family", "EV"]); w.writeheader(); w.writerows(rows)
    print("wrote", args.out, flush=True)

if __name__ == "__main__":
    main()
