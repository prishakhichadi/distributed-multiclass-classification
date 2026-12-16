# noiseless case of arXiv:2607.19334

import json
import math
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(0)
NMAX = 80


def first_split(K, d, nmax=NMAX):
    # first agent that splits each pair
    X = rng.standard_normal((K, d))
    W = rng.standard_normal((nmax, d))
    S = (X @ W.T) > 0
    j, k = np.triu_indices(K, 1)
    diff = S[j] != S[k]
    idx = np.where(diff.any(1), diff.argmax(1), nmax)
    return idx


def hyperplane_experiment(K, d, trials):
    Ns = np.arange(NMAX + 1)
    p_coll = np.zeros(NMAX + 1)
    pairs = np.zeros(NMAX + 1)
    for _ in range(trials):
        idx = first_split(K, d)
        still = idx[None, :] >= Ns[:, None]
        pairs += still.sum(1)
        p_coll += still.any(1)
    return p_coll / trials, pairs / trials


def union_bound(K, d, n_theta=400_000):
    a = rng.standard_normal((n_theta, d))
    b = rng.standard_normal((n_theta, d))
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    q = 1 - np.arccos(np.clip(cos, -1, 1)) / np.pi
    Ns = np.arange(NMAX + 1)
    return math.comb(K, 2) * np.array([np.mean(q ** n) for n in Ns])


def n_needed(p_coll, delta):
    ok = np.where(p_coll <= delta)[0]
    return int(ok[0]) if len(ok) else None


def separable(X, y):
    K, d = X.shape
    A = -y[:, None] * np.hstack([X, np.ones((K, 1))])
    res = linprog(np.zeros(d + 1), A_ub=A, b_ub=-np.ones(K), bounds=[(None, None)] * (d + 1), method="highs")
    return res.status == 0


def cover(d, K):
    return sum(math.comb(K - 1, j) for j in range(d + 1)) / 2 ** (K - 1)


if __name__ == "__main__":
    delta = 0.1
    out = {"delta": delta, "hyperplanes": [], "cover": []}

    print("== random hyperplanes: agents needed for P(collision) <= 0.1 ==")
    for K in [8, 32, 128]:
        rate = 2 * math.log2(K) + math.log2(1 / delta)
        for d in [2, 4, 8, 16, 32, 64, 128]:
            trials = 2000 if K <= 32 else 500
            p, pairs = hyperplane_experiment(K, d, trials)
            ub = union_bound(K, d)
            n_sim, n_ub = n_needed(p, delta), n_needed(ub, delta)
            rel = abs(pairs[5] - ub[5]) / ub[5]
            out["hyperplanes"].append(dict(K=K, d=d, trials=trials, n_sim=n_sim, n_union=n_ub, rate=rate,
                                           p_coll=p.tolist(), union=ub.tolist(), pairs=pairs.tolist()))
            print(f"K={K:<4} d={d:<4} N_sim={n_sim}  N_union={n_ub}  2log2K+log2(1/delta)={rate:.1f}  "
                  f"pairs vs identity rel err @N=5: {rel:.3f}")

    print("\n== random subsets: fraction of random labellings that are separable (K = 32) ==")
    K = 32
    for d in [2, 4, 8, 12, 14, 15, 16, 17, 18, 20, 24, 31]:
        T = 300
        hits = 0
        for _ in range(T):
            X = rng.standard_normal((K, d))
            y = rng.choice([-1.0, 1.0], size=K)
            hits += separable(X, y)
        out["cover"].append(dict(d=d, empirical=hits / T, formula=cover(d, K), trials=T))
        print(f"d={d:<3} LP: {hits / T:.3f}   Cover: {cover(d, K):.3f}")

    with open("results_noiseless.json", "w") as f:
        json.dump(out, f)
