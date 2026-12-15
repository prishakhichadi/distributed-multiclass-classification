# Noiseless part of "Fundamental limits of distributed multiclass classification
# from simple binary decisions" (Papageorgiou, Nomula, Ganesh, Jaggi, Parag), arXiv:2607.19334
#
# Setup: K class centres x_k ~ N(0, I_d). Agent i draws a uniform direction w_i on the
# sphere and reports sign(w_i . x). Class k gets the codeword (sign(w_i . x_k))_i.
# Question: how many agents N until all K codewords are distinct w.p. >= 1 - delta?
#
# What I check here:
#  1. N needed (simulated) vs the 2 log2 K + log2(1/delta) rate from Thm 1 / Thm 2
#  2. the union bound used in the proof of Thm 1:
#       P(collision) <= E[#colliding pairs] = C(K,2) E[(1 - theta/pi)^N]
#     where theta is the angle between two independent centres. The middle term is
#     an exact identity, so the simulation should hit it on the nose.
#  3. random subsets: a random +-1 labelling of the K centres is only usable if it is
#     linearly (affinely) separable. Compare the LP acceptance rate with Cover's formula
#     p(d, K) = 2^-(K-1) sum_{j=0}^{d} C(K-1, j)   (Lemma 1)

import json
import math
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(0)
NMAX = 80


def first_split(K, d, nmax=NMAX):
    """One trial. Returns, for every pair of classes, the index of the first agent
    that separates them (nmax if none of the nmax agents does)."""
    X = rng.standard_normal((K, d))
    W = rng.standard_normal((nmax, d))  # direction is all that matters, no need to normalise
    S = (X @ W.T) > 0  # K x nmax codewords
    j, k = np.triu_indices(K, 1)
    diff = S[j] != S[k]
    idx = np.where(diff.any(1), diff.argmax(1), nmax)
    return idx


def hyperplane_experiment(K, d, trials):
    """Returns P(collision at N) and E[#colliding pairs at N] for N = 0..NMAX."""
    Ns = np.arange(NMAX + 1)
    p_coll = np.zeros(NMAX + 1)
    pairs = np.zeros(NMAX + 1)
    for _ in range(trials):
        idx = first_split(K, d)
        # pair still colliding with N agents  <=>  first separating agent index >= N
        still = idx[None, :] >= Ns[:, None]
        pairs += still.sum(1)
        p_coll += still.any(1)
    return p_coll / trials, pairs / trials


def union_bound(K, d, n_theta=400_000):
    """C(K,2) E[(1 - theta/pi)^N], theta = angle between two independent N(0, I_d)."""
    a = rng.standard_normal((n_theta, d))
    b = rng.standard_normal((n_theta, d))
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    q = 1 - np.arccos(np.clip(cos, -1, 1)) / np.pi  # prob a random hyperplane misses the pair
    Ns = np.arange(NMAX + 1)
    return math.comb(K, 2) * np.array([np.mean(q ** n) for n in Ns])


def n_needed(p_coll, delta):
    ok = np.where(p_coll <= delta)[0]
    return int(ok[0]) if len(ok) else None


def separable(X, y):
    # feasibility LP: find (w, b) with y_k (w . x_k + b) >= 1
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
            # how well does the exact identity E[#pairs] = C(K,2) E[q^N] hold? (relative error at N = 5)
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
