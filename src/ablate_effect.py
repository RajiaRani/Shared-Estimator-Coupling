#!/usr/bin/env python
"""INDEPENDENT FUNCTIONAL (CAUSAL) DIAGNOSTIC via ABLATION (R2 / Meta fix #1). Probe fit on 40k train_rho."""
import argparse, csv, itertools, os
import numpy as np
import torch
import analyze_real as A
from analyze_stats import top_alive
from repro_firing import hungarian_mean
import extract_real as E
from labels import recover_val_labels

ADJ = [("clip_b16", "clip_l14"), ("clip_l14", "clip_h14"), ("clip_h14", "clip_g14"),
       ("clip_g14", "clip_bigg14"), ("dino_s", "dino_b"), ("dino_b", "dino_l"), ("dino_l", "dino_g")]


def fit_probe(H, y, C, lam=1e-2):
    N, d = H.shape
    Hm = H.mean(0)
    Hc = (H - Hm).astype(np.float32)
    Y = np.zeros((N, C), np.float32)
    Y[np.arange(N), y] = 1.0
    Ym = Y.mean(0)
    G = Hc.T @ Hc + (lam * N) * np.eye(d, dtype=np.float32)
    W = np.linalg.solve(G, Hc.T @ (Y - Ym)).astype(np.float32)
    b = (Ym - Hm @ W).astype(np.float32)
    return W, b


def effect_vectors(sae, st, Hev, y, W, b, K, C, dev, min_active=5):
    F = A.encode_sae(sae, st, Hev, dev)
    al = top_alive(F, K)
    Draw = sae.dec.weight.detach().cpu().numpy().T.astype(np.float32)
    L = (Hev @ W + b).astype(np.float32)
    ok0 = (L.argmax(1) == y)
    Eacc = np.zeros((len(al), C), np.float32)
    Elog = np.zeros((len(al), C), np.float32)
    for r, f in enumerate(al):
        act = np.flatnonzero(F[:, f] > 0)
        if len(act) < min_active:
            continue
        dW = Draw[f] @ W
        Lf = L[act] - F[act, f][:, None] * dW[None, :]
        okf = (Lf.argmax(1) == y[act])
        delta = ok0[act].astype(np.float32) - okf.astype(np.float32)
        ya = y[act]
        cnt = np.maximum(np.bincount(ya, minlength=C).astype(np.float32), 1.0)
        Eacc[r] = np.bincount(ya, weights=delta, minlength=C).astype(np.float32) / cnt
        Elog[r] = (-float(F[act, f].mean())) * dW

    def norm(X):
        X = X - X.mean(1, keepdims=True)
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    return norm(Eacc), norm(Elog), al, F


def match(Ea, Eb):
    return hungarian_mean(np.abs(Ea @ Eb.T))


def pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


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
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-probe", type=int, default=40000)
    ap.add_argument("--n-eval", type=int, default=8000)
    ap.add_argument("--out", default="results_ablate")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, m = args.K, args.width_mult * args.K
    os.makedirs(args.out, exist_ok=True)
    cfg = E.load_cfg(args.config)
    n_match = int(cfg.get("n_match", 10000))
    y_full = recover_val_labels(cfg, n_match + args.n_probe)
    y_val_all = y_full[:n_match]
    y_tr_all = y_full[n_match:n_match + args.n_probe]
    C = int(y_full.max()) + 1
    keys = [k for k in A.CLIP + A.DINO if os.path.exists(os.path.join(args.acts_dir, f"acts_{k}.npz"))]
    print(f"corpus={args.corpus} K={K} classes={C} probe_fit<={args.n_probe}(train_rho) "
          f"effect_eval<={args.n_eval}(val_rho) | models={keys}", flush=True)

    data, Eacc0, Elog0, code0 = {}, {}, {}, {}
    for k in keys:
        vH, tH = A.load_split(args.acts_dir, k, args.rho)
        npr = min(args.n_probe, tH.shape[0], len(y_tr_all))
        nev = min(args.n_eval, vH.shape[0], len(y_val_all))
        Hpb, ypb = tH[:npr], y_tr_all[:npr]
        Hev, yev = vH[:nev], y_val_all[:nev]
        tHsae = tH[:args.n_train]
        W, b = fit_probe(Hpb, ypb, C, args.lam)
        probe_acc = float(((Hev @ W + b).argmax(1) == yev).mean())

        Es_acc, Es_log, alives, codes = [], [], [], []
        for s in range(args.seeds):
            sae, st = A.train_sae(tHsae, m, K, args.sae_steps, args.lr, s, dev)
            Ea, El, al, F = effect_vectors(sae, st, Hev, yev, W, b, K, C, dev)
            Es_acc.append(Ea); Es_log.append(El); alives.append(al); codes.append(F)

        corr, sfa, sfl = [], [], []
        for i, j in itertools.combinations(range(args.seeds), 2):
            corr.append(A.matched_fraction(codes[i][:, alives[i]], codes[j][:, alives[j]], K, args.tau))
            sfa.append(match(Es_acc[i], Es_acc[j]))
            sfl.append(match(Es_log[i], Es_log[j]))
        data[k] = {"probe_acc": probe_acc, "corr_seedfloor": float(np.mean(corr)),
                   "ablate_acc_seedfloor": float(np.mean(sfa)),
                   "ablate_logit_seedfloor": float(np.mean(sfl))}
        Eacc0[k], Elog0[k], code0[k] = Es_acc[0], Es_log[0], codes[0].astype(np.float16)
        print(f"  {k:12s} probe_acc={probe_acc:.3f} corr_sf={data[k]['corr_seedfloor']:.3f} "
              f"ablAcc_sf={data[k]['ablate_acc_seedfloor']:.3f} "
              f"ablLogit_sf={data[k]['ablate_logit_seedfloor']:.3f}", flush=True)

    for (a, bb) in ADJ:
        if a in code0 and bb in code0:
            data[a]["transfer"] = A.matched_fraction(code0[a].astype(np.float32),
                                                     code0[bb].astype(np.float32), K, args.tau)
            data[a]["ablate_acc_transfer"] = match(Eacc0[a], Eacc0[bb])
            data[a]["ablate_logit_transfer"] = match(Elog0[a], Elog0[bb])

    cols = ["corpus", "model", "probe_acc", "corr_seedfloor", "ablate_acc_seedfloor",
            "ablate_logit_seedfloor", "transfer", "ablate_acc_transfer", "ablate_logit_transfer"]
    fp = os.path.join(args.out, f"ablate_{args.corpus}.csv")
    with open(fp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for k, d in data.items():
            w.writerow([args.corpus, k] + [round(d[c], 4) if isinstance(d.get(c), float) else "" for c in cols[2:]])
    print(f"wrote {fp}", flush=True)

    tr = [(k, d) for k, d in data.items() if isinstance(d.get("transfer"), float)]
    if len(tr) >= 3:
        t = [d["transfer"] for _, d in tr]
        pa = np.mean([d["probe_acc"] for _, d in tr])
        print(f"\n===== correlate each reproducibility measure with transfer (n={len(tr)}, {args.corpus}, "
              f"mean probe_acc={pa:.3f}) =====")
        for key, lab in [("corr_seedfloor", "activation seed floor (shared estimator)"),
                         ("ablate_acc_seedfloor", "ABLATION accuracy-damage (causal, nonlinear)"),
                         ("ablate_logit_seedfloor", "ablation logit-change (= probe-projected decoder)")]:
            print(f"  r({lab:<48s}, transfer) = {pearson([d[key] for _, d in tr], t):+.3f}")
        print(f"\n  functional cross-scale correspondence (mean ablate_acc_transfer) = "
              f"{np.mean([d['ablate_acc_transfer'] for _, d in tr]):.3f}")
        print(f"  (trust ONLY if mean probe_acc > ~0.4)\n")


if __name__ == "__main__":
    main()
