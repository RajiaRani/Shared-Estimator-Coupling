#!/usr/bin/env python
"""Q4/Q8 -- LLM coupling analysis: does the activation-vs-weight split hold in Pythia SAEs?"""
import argparse, csv, itertools, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from repro_firing import hungarian_mean

LADDER = ["pythia_70m", "pythia_160m", "pythia_410m", "pythia_1b", "pythia_1p4b", "pythia_2p8b"]
ADJ = [(LADDER[i], LADDER[i + 1]) for i in range(len(LADDER) - 1)]


def _unit(W):
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)


def dec_dirs(sae):
    return _unit(sae.dec.weight.detach().cpu().numpy().T)


def pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    return pearson(np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations_llm")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau-seed", type=float, default=0.5)
    ap.add_argument("--tau-transfer", type=float, default=0.3)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--out", default="results_llm")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, m = args.K, args.width_mult * args.K
    os.makedirs(args.out, exist_ok=True)
    keys = [k for k in LADDER if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"ladder present: {keys} | K={K} dev={dev}", flush=True)
    data, code0 = {}, {}
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        vH, tH = vH[:args.n_val], tH[:args.n_train]
        saes, codes, alive = [], [], []
        for s in range(args.seeds):
            sae, st = A.train_sae(tH, m, K, args.sae_steps, args.lr, s, dev)
            F = A.encode_sae(sae, st, vH, dev)
            saes.append(sae); codes.append(F); alive.append(top_alive(F, K))
        corr, dcos = [], []
        for i, j in itertools.combinations(range(len(saes)), 2):
            corr.append(A.matched_fraction(codes[i][:, alive[i]], codes[j][:, alive[j]], K, args.tau_seed))
            dcos.append(hungarian_mean(np.abs(dec_dirs(saes[i])[alive[i]] @ dec_dirs(saes[j])[alive[j]].T)))
        data[k] = {"seed_floor": float(np.mean(corr)), "decoder_cos": float(np.mean(dcos))}
        code0[k] = codes[0].astype(np.float16)
        print(f"  {k:12s} seed_floor={data[k]['seed_floor']:.3f} decoder_cos={data[k]['decoder_cos']:.3f}", flush=True)
    for a, b in ADJ:
        if a in code0 and b in code0:
            data[a]["transfer"] = A.matched_fraction(code0[a].astype(np.float32), code0[b].astype(np.float32), K, args.tau_transfer)
    fp = os.path.join(args.out, "llm_coupling.csv")
    cols = ["model", "seed_floor", "decoder_cos", "transfer"]
    with open(fp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for k in keys:
            d = data[k]
            w.writerow([k] + [round(d.get(c, ""), 4) if isinstance(d.get(c), float) else "" for c in cols[1:]])
    tr = [(k, data[k]) for k in keys if isinstance(data[k].get("transfer"), float)]
    if len(tr) >= 3:
        t = [d["transfer"] for _, d in tr]; sf = [d["seed_floor"] for _, d in tr]; dc = [d["decoder_cos"] for _, d in tr]
        print(f"\n===== LLM coupling (Pythia, n={len(tr)} transfer-bearing rungs) =====")
        print(f"  activation seed floor -> transfer : Pearson {pearson(sf, t):+.3f}  Spearman {spearman(sf, t):+.3f}")
        print(f"  weight decoder cosine -> transfer : Pearson {pearson(dc, t):+.3f}  Spearman {spearman(dc, t):+.3f}")
        print("  READ: activation positive + decoder not => the split reproduces in LLMs (scope-broadening; small n).")
    else:
        print("\n(need >=3 transfer-bearing rungs; extract more of the ladder.)")
    print(f"wrote {fp}", flush=True)


if __name__ == "__main__":
    main()
