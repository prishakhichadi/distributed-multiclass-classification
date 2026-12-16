# noisy case, sections 3-4. sigma = 1, tau = rho, true class is always 0

import json
import math
import numpy as np
from scipy.special import betainc, log_ndtr
from scipy.stats import binom

rng = np.random.default_rng(1)
K = 32


def logQ(t):
    return log_ndtr(-t)


def decode(G, Zp, rho):
    # G: (T, K, N), Zp: (T, N). exact ML for orthonormal u, pseudo-ML for random u
    T, _, Nmax = G.shape
    C = G > 0
    B = (G[:, 0, :] + Zp) > 0
    mism = C != B[:, None, :]

    # random tie-breaking
    dH = np.cumsum(mism, axis=2) + rng.random((T, K, 1)) * 0.5
    ham_err = (dH.argmin(1) != 0).mean(0)

    lp = logQ(np.abs(G))
    l1p = np.log1p(-np.exp(lp))
    ll = np.cumsum(np.where(mism, lp, l1p), axis=2)
    ml_err = (ll.argmax(1) != 0).mean(0)
    return ham_err, ml_err


def orthogonal(rho, Nmax, trials, batch=2000):
    # projections are iid gaussians, d doesn't matter
    ham, ml = np.zeros(Nmax), np.zeros(Nmax)
    for _ in range(trials // batch):
        G = rho * rng.standard_normal((batch, K, Nmax))
        Zp = rng.standard_normal((batch, Nmax))
        h, m = decode(G, Zp, rho)
        ham += h; ml += m
    n = trials // batch
    return ham / n, ml / n


def random_hyperplanes(rho, d, Nmax, trials, batch=500):
    ham, ml = np.zeros(Nmax), np.zeros(Nmax)
    for _ in range(trials // batch):
        X = rho * rng.standard_normal((batch, K, d))
        z = rng.standard_normal((batch, d))
        U = rng.standard_normal((batch, Nmax, d))
        U /= np.linalg.norm(U, axis=2, keepdims=True)
        G = np.einsum("tkd,tnd->tkn", X, U)
        Zp = np.einsum("td,tnd->tn", z, U)
        h, m = decode(G, Zp, rho)
        ham += h; ml += m
    n = trials // batch
    return ham / n, ml / n


def flip_prob(rho):
    return math.atan(1 / rho) / math.pi


def p_flip_sim(rho, n=2_000_000):
    g = rho * rng.standard_normal(n)
    z = rng.standard_normal(n)
    return np.mean(np.sign(g) != np.sign(g + z))


def prop1(rho, N):
    # eq 20, ties count as errors
    p = flip_prob(rho)
    r = np.arange(N + 1)
    F = binom.cdf(r, N, 0.5)
    return float(np.sum(binom.pmf(r, N, p) * (1 - (1 - F) ** (K - 1))))


def prop1_ties(rho, N):
    # prop 1 with random ties: P(win | r) = ((a+f)^K - a^K) / (K f)
    p = flip_prob(rho)
    r = np.arange(N + 1)
    a = 1 - binom.cdf(r, N, 0.5)
    f = binom.pmf(r, N, 0.5)
    win = ((a + f) ** K - a ** K) / (K * f)
    return float(1 - np.sum(binom.pmf(r, N, p) * win))


def chernoff_bsc(rho, N):
    p = flip_prob(rho)
    return (K - 1) * (0.5 + math.sqrt(p * (1 - p))) ** N


def chernoff_ml(rho, N, n=2_000_000):
    # eq 17
    q = np.exp(logQ(rho * np.abs(rng.standard_normal(n))))
    E = -math.log(0.5 * np.mean(np.sqrt(1 - q) + np.sqrt(q)) ** 2)
    return (K - 1) * math.exp(-N * E)


def hamming_floor(rho, d, n=400_000):
    # prop 3, eq 31
    R = np.sqrt(rng.chisquare(d, n))
    G = rng.standard_normal(n)
    S = np.sqrt(rng.chisquare(d - 1, n))
    cos_a = (rho * R + G) / np.sqrt((rho * R + G) ** 2 + S ** 2)
    I = betainc((d - 1) / 2, (d - 1) / 2, (1 + cos_a) / 2)
    return float(np.mean(1 - I ** (K - 1)))


if __name__ == "__main__":
    out = {"K": K, "table1": [], "orthogonal": [], "random": []}

    print("== lemma 3: flip probability ==")
    for rho in [0.1, 0.5, 1, 2, 5, 10]:
        ps = p_flip_sim(rho)
        out["table1"].append(dict(rho=rho, formula=flip_prob(rho), sim=float(ps)))
        print(f"rho={rho:<4}  arctan(1/rho)/pi = {flip_prob(rho):.3f}   simulated = {ps:.3f}")

    print("\n== orthogonal hyperplanes, K = 32, 10^4 trials ==")
    Nmax = 40
    for rho in [1, 2]:
        ham, ml = orthogonal(rho, Nmax, 10_000)
        Ns = np.arange(1, Nmax + 1)
        row = dict(rho=rho, N=Ns.tolist(), ham=ham.tolist(), ml=ml.tolist(),
                   prop1=[prop1(rho, n) for n in Ns],
                   prop1_ties=[prop1_ties(rho, n) for n in Ns],
                   bsc=[chernoff_bsc(rho, n) for n in Ns],
                   ml_bound=[chernoff_ml(rho, n, 200_000) for n in Ns])
        out["orthogonal"].append(row)
        for n in [5, 10, 20, 30, 40]:
            i = n - 1
            print(f"rho={rho} N={n:<3} hamming sim={ham[i]:.4f}  prop1={row['prop1'][i]:.4f}  with ties={row['prop1_ties'][i]:.4f}  "
                  f"ML sim={ml[i]:.4f}  bsc bound={row['bsc'][i]:.3g}  ML bound={row['ml_bound'][i]:.3g}")

    print("\n== random hyperplanes, K = 32, rho = 2, 10^4 trials ==")
    rho = 2
    for d in [5, 20, 100]:
        ham, ml = random_hyperplanes(rho, d, Nmax, 10_000)
        fl = hamming_floor(rho, d)
        out["random"].append(dict(rho=rho, d=d, N=list(range(1, Nmax + 1)), ham=ham.tolist(),
                                  pml=ml.tolist(), floor=fl))
        print(f"d={d:<4} hamming floor (prop 3) = {fl:.4f}")
        for n in [5, 10, 20, 30, 40]:
            print(f"   N={n:<3} hamming={ham[n-1]:.4f}  pseudo-ML={ml[n-1]:.4f}")

    with open("results_noisy.json", "w") as f:
        json.dump(out, f)
