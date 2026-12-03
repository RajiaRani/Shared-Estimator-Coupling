import argparse, csv, os
import numpy as np
import torch

CLIP = ["clip_b16", "clip_l14", "clip_h14", "clip_g14", "clip_bigg14"]
DINO = ["dino_s", "dino_b", "dino_l", "dino_g"]
SCALE_PAIRS = ([(CLIP[i], CLIP[i + 1]) for i in range(len(CLIP) - 1)]
               + [("clip_b16", "clip_bigg14")]
               + [(DINO[i], DINO[i + 1]) for i in range(len(DINO) - 1)])
PARADIGM_PAIRS = [("clip_b16", "dino_b"), ("clip_l14", "dino_l")]
ANCHORS = ["clip_l14", "dino_b"]


def load_split(acts_dir, key, rho):
    d = np.load(os.path.join(acts_dir, "acts_%s.npz" % key))
    return (d["val_rho%s" % rho].astype(np.float32),
            d["train_rho%s" % rho].astype(np.float32))


def fit_pca(H, K):
    Hc = H - H.mean(0)
    _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
    return Vt[:K]


def encode_pca(comps, H):
    return (H - H.mean(0)) @ comps.T


def topk_by_var(H, K):
    return np.argsort(H.var(0))[::-1][:K]


class TopKSAE(torch.nn.Module):
    def __init__(self, d, m, k):
        super().__init__()
        self.enc = torch.nn.Linear(d, m)
        self.dec = torch.nn.Linear(m, d, bias=False)
        self.k = k

    def encode(self, x):
        z = self.enc(x)
        vals, idx = z.topk(self.k, dim=-1)
        out = torch.zeros_like(z)
        out.scatter_(-1, idx, torch.relu(vals))
        return out

    def forward(self, x):
        return self.dec(self.encode(x))


def train_sae(H, m, k, steps, lr, seed, device):
    torch.manual_seed(seed)
    X = torch.tensor(H, dtype=torch.float32, device=device)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    sae = TopKSAE(X.shape[1], m, k).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = Xn.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n, (min(1024, n),), device=device)
        xb = Xn[idx]
        loss = ((sae(xb) - xb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return sae, (mu, sd)


def encode_sae(sae, stats, H, device):
    mu, sd = stats
    with torch.no_grad():
        X = (torch.tensor(H, dtype=torch.float32, device=device) - mu) / sd
        return sae.encode(X).cpu().numpy()


def _colnorm(F):
    F = F - F.mean(0, keepdims=True)
    return F / (np.linalg.norm(F, axis=0, keepdims=True) + 1e-8)


def matched_fraction(F_A, F_B, K, tau, alive_frac=1e-3):
    def top_alive(F):
        alive = (np.abs(F) > 1e-6).mean(0) > alive_frac
        idx = np.where(alive)[0]
        if len(idx) == 0:
            idx = np.arange(F.shape[1])
        order = idx[np.argsort(F[:, idx].var(0))[::-1]]
        return order[:K]
    ia, ib = top_alive(F_A), top_alive(F_B)
    if len(ia) == 0 or len(ib) == 0:
        return 0.0
    a, b = _colnorm(F_A[:, ia]), _colnorm(F_B[:, ib])
    S = np.abs(a.T @ b)
    best = S.max(1)
    return float((best > tau).mean())


def transfer_T(F_A, F_B, K, tau, rng):
    fas = matched_fraction(F_A, F_B, K, tau)
    perm = rng.permutation(F_A.shape[1])
    fas_self = max(matched_fraction(F_A, F_A[:, perm], K, tau), 1e-6)
    rand = rng.standard_normal((F_A.shape[0], F_A.shape[1]))
    fas_rand = matched_fraction(F_A, rand, K, tau)
    return (fas - fas_rand) / (fas_self - fas_rand + 1e-9), fas


def mutual_knn(A, B, k=10):
    A, B = A - A.mean(0), B - B.mean(0)
    n = A.shape[0]
    k = min(k, n - 1)
    def nn(X):
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        s = Xn @ Xn.T
        np.fill_diagonal(s, -np.inf)
        return np.argsort(-s, axis=1)[:, :k]
    na, nb = nn(A), nn(B)
    return float(np.mean([len(set(na[i]) & set(nb[i])) / k for i in range(n)]))


def linear_cka(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    hsic = np.linalg.norm(A.T @ B) ** 2
    return float(hsic / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B) + 1e-9))


def procrustes(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    A = A / (np.linalg.norm(A) + 1e-8)
    B = B / (np.linalg.norm(B) + 1e-8)
    D = max(A.shape[1], B.shape[1])
    A = np.pad(A, ((0, 0), (0, D - A.shape[1])))
    B = np.pad(B, ((0, 0), (0, D - B.shape[1])))
    U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    R = U @ Vt
    return float(1.0 - np.linalg.norm(A @ R - B) ** 2 / 2.0)


def geometry(A, B, rng, k=10):
    perm = rng.permutation(B.shape[0])
    return {
        "mutual_knn": mutual_knn(A, B, k), "mutual_knn_null": mutual_knn(A, B[perm], k),
        "cka": linear_cka(A, B), "cka_null": linear_cka(A, B[perm]),
        "procrustes": procrustes(A, B), "procrustes_null": procrustes(A, B[perm]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", default="activations")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--width-mult", type=int, default=8)
    ap.add_argument("--sae-steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rho, K, tau = args.rho, args.K, args.tau
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    os.makedirs(args.out, exist_ok=True)

    keys = [k for k in CLIP + DINO
            if os.path.exists(os.path.join(args.acts_dir, "acts_%s.npz" % k))]
    print("models present:", keys, "| device", dev, "rho", rho, "K", K, "tau", tau, flush=True)

    val, dec = {}, {}
    for k in keys:
        vH, tH = load_split(args.acts_dir, k, rho)
        val[k] = vH
        comps = fit_pca(tH, K)
        sae, stats = train_sae(tH, args.width_mult * K, K, args.sae_steps, args.lr, 0, dev)
        dec[k] = {
            "raw": vH[:, topk_by_var(tH, K)],
            "pca": encode_pca(comps, vH),
            "sae_topk": encode_sae(sae, stats, vH, dev),
        }
        print("  fit", k, "d=", vH.shape[1], "Nval=", vH.shape[0], flush=True)

    trows, grows = [], []
    for tag, pairs in [("scale", SCALE_PAIRS), ("paradigm", PARADIGM_PAIRS)]:
        for a, b in pairs:
            if a not in val or b not in val:
                continue
            for decomp in ("raw", "pca", "sae_topk"):
                T, fas = transfer_T(dec[a][decomp], dec[b][decomp], K, tau, rng)
                trows.append({"gap": tag, "A": a, "B": b, "decomp": decomp,
                              "FAS": round(fas, 4), "T": round(T, 4)})
            g = geometry(val[a], val[b], rng)
            grows.append({"gap": tag, "A": a, "B": b,
                          **{kk: round(vv, 4) for kk, vv in g.items()}})
            print("  ", tag, a, "->", b, "mknn=%.3f/%.3f" % (g["mutual_knn"], g["mutual_knn_null"]),
                  flush=True)

    srows = []
    for anc in ANCHORS:
        if anc not in val:
            continue
        _, tH = load_split(args.acts_dir, anc, rho)
        codes = []
        for s in range(args.seeds):
            sae, stats = train_sae(tH, args.width_mult * K, K, args.sae_steps, args.lr, s, dev)
            codes.append(encode_sae(sae, stats, val[anc], dev))
        seed_T = np.mean([transfer_T(codes[i], codes[j], K, tau, rng)[0]
                          for i in range(len(codes)) for j in range(i + 1, len(codes))])
        nxt = {"clip_l14": "clip_h14", "dino_b": "dino_l"}.get(anc)
        scale_T = next((r["T"] for r in trows if r["decomp"] == "sae_topk"
                        and r["A"] == anc and r["B"] == nxt), float("nan"))
        srows.append({"anchor": anc, "T_seed": round(float(seed_T), 4),
                      "T_scale": round(float(scale_T), 4),
                      "delta": round(float(scale_T - seed_T), 4)})
        print("  seed-denom", anc, "T_seed=%.3f T_scale=%.3f" % (seed_T, scale_T), flush=True)

    def dump(name, rows, cols):
        with open(os.path.join(args.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    dump("transfer_real.csv", trows, ["gap", "A", "B", "decomp", "FAS", "T"])
    dump("geometry_real.csv", grows, ["gap", "A", "B", "mutual_knn", "mutual_knn_null",
                                      "cka", "cka_null", "procrustes", "procrustes_null"])
    dump("seed_delta_real.csv", srows, ["anchor", "T_seed", "T_scale", "delta"])

    sae_scale = [r["T"] for r in trows if r["decomp"] == "sae_topk" and r["gap"] == "scale"]
    pca_scale = [r["T"] for r in trows if r["decomp"] == "pca" and r["gap"] == "scale"]
    with open("FINDINGS_REAL.md", "w") as f:
        f.write("# FINDINGS (real ImageNet-1k activations)\n\n")
        f.write("rho=%s K=%d tau=%s SAE_width=%d seeds=%d\n\n"
                % (rho, K, tau, args.width_mult * K, args.seeds))
        f.write("- SAE dictionary transfer T across scale: mean %.3f (range %.3f-%.3f)\n"
                % (np.nanmean(sae_scale), np.nanmin(sae_scale), np.nanmax(sae_scale)))
        f.write("- PCA transfer T across scale: mean %.3f\n" % np.nanmean(pca_scale))
        gm = np.mean([r["mutual_knn"] for r in grows if r["gap"] == "scale"])
        gn = np.mean([r["mutual_knn_null"] for r in grows if r["gap"] == "scale"])
        f.write("- Geometry mutual-kNN across scale: mean %.3f (shuffle null %.3f)\n" % (gm, gn))
        for r in srows:
            f.write("- %s: Delta = T_scale(%s) - T_seed(%s) = %s\n"
                    % (r["anchor"], r["T_scale"], r["T_seed"], r["delta"]))
    print("OK wrote results/*.csv + FINDINGS_REAL.md", flush=True)


if __name__ == "__main__":
    main()
