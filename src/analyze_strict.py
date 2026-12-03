import numpy as np
import analyze_real as A


def matched_fraction_1to1(F_A, F_B, K, tau, alive_frac=1e-3):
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
    a, b = A._colnorm(F_A[:, ia]), A._colnorm(F_B[:, ib])
    S = np.abs(a.T @ b).copy()
    na, nb = S.shape
    matched = 0
    for _ in range(min(na, nb)):
        r, c = divmod(int(np.argmax(S)), nb)
        if S[r, c] <= tau:
            break
        matched += 1
        S[r, :] = -1.0
        S[:, c] = -1.0
    return float(matched / len(ia))


A.matched_fraction = matched_fraction_1to1

if __name__ == "__main__":
    A.main()
