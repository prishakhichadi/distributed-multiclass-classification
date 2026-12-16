# estimated centres: codewords built from the mean of m noisy samples per class.
# claim: same as known centres with rho_eff^2 = m rho^4 / ((m+1) rho^2 + 1)

import json
import math
import numpy as np
from scipy.special import log_ndtr
from noisy import hamming_floor

rng = np.random.default_rng(2)
K = 32


def rho_eff(rho, m):
    if m == math.inf:
        return rho
    return math.sqrt(m * rho ** 4 / ((m + 1) * rho ** 2 + 1))


def errors(Ghat, Gtrue, Zp, scales):
    # codewords from Ghat (estimated centres), test bits from the true centre of class 0.
    # ML uses p = Q(s |u . xhat|) for each s in scales
    T, _, Nmax = Ghat.shape
    B = (Gtrue[:, 0, :] + Zp) > 0
    mism = (Ghat > 0) != B[:, None, :]
    dH = np.cumsum(mism, axis=2) + rng.random((T, K, 1)) * 0.5
    out = [(dH.argmin(1) != 0).mean(0)]
    for s in scales:
        lp = log_ndtr(-s * np.abs(Ghat))
        l1p = np.log1p(-np.exp(lp))
        ll = np.cumsum(np.where(mism, lp, l1p), axis=2)
        out.append((ll.argmax(1) != 0).mean(0))
    return out


def simulate(rho, m, Nmax, trials, d=None, batch=2000):
    # d=None: orthogonal hyperplanes (projections are iid). otherwise random hyperplanes in R^d
    lam = 1.0 if m == math.inf else rho ** 2 / (rho ** 2 + 1 / m)
    s_eff = 1.0 if m == math.inf else math.sqrt(1 + rho ** 2 / (m * rho ** 2 + 1))
    scales = [1.0, lam / s_eff]  # naive plug-in, corrected
    tot = np.zeros((3, Nmax))
    nb = trials // batch
    for _ in range(nb):
        if d is None:
            G = rho * rng.standard_normal((batch, K, Nmax))
            E = rng.standard_normal((batch, K, Nmax)) / math.sqrt(m)
            Zp = rng.standard_normal((batch, Nmax))
        else:
            X = rho * rng.standard_normal((batch, K, d))
            Eb = rng.standard_normal((batch, K, d)) / math.sqrt(m)
            z = rng.standard_normal((batch, d))
            U = rng.standard_normal((batch, Nmax, d))
            U /= np.linalg.norm(U, axis=2, keepdims=True)
            G = np.einsum("tkd,tnd->tkn", X, U)
            E = np.einsum("tkd,tnd->tkn", Eb, U)
            Zp = np.einsum("td,tnd->tn", z, U)
        tot += np.array(errors(G + E, G, Zp, scales))
    return tot / nb


def known(rho, Nmax, trials, d=None):
    # known centres at a given rho (the paper's setting)
    return simulate(rho, math.inf, Nmax, trials, d)


def n_needed(err, delta):
    ok = np.where(err <= delta)[0]
    return int(ok[0]) + 1 if len(ok) else None


if __name__ == "__main__":
    out = {"K": K, "check": [], "agents": [], "floor": []}
    Nmax, T = 40, 20_000

    print("== does estimation = known centres at rho_eff? (rho = 2) ==")
    rho = 2
    for d in [None, 20]:
        for m in [1, 3, 10]:
            r = rho_eff(rho, m)
            est = simulate(rho, m, Nmax, T, d)
            ref = known(r, Nmax, T, d)
            name = "orthogonal" if d is None else f"random d={d}"
            out["check"].append(dict(geom=name, m=m, rho_eff=r, ham=est[0].tolist(), naive=est[1].tolist(),
                                     corrected=est[2].tolist(), ref_ham=ref[0].tolist(), ref_ml=ref[1].tolist()))
            print(f"{name:<12} m={m:<3} rho_eff={r:.3f}")
            for n in [10, 20, 30]:
                i = n - 1
                print(f"    N={n}: hamming {est[0][i]:.4f} vs {ref[0][i]:.4f} | "
                      f"ML corrected {est[2][i]:.4f} vs {ref[1][i]:.4f} | ML naive {est[1][i]:.4f}")

    print("\n== agents needed for P(error) <= 0.05, orthogonal hyperplanes ==")
    Nmax = 80
    ms = [1, 2, 3, 5, 10, 20, 50, 100, math.inf]
    for rho in [1, 2, 4]:
        for m in ms:
            e = simulate(rho, m, Nmax, 10_000)
            row = dict(rho=rho, m=None if m == math.inf else m, rho_eff=rho_eff(rho, m),
                       ham=n_needed(e[0], 0.05), naive=n_needed(e[1], 0.05), corrected=n_needed(e[2], 0.05))
            out["agents"].append(row)
            print(f"rho={rho} m={str(m):<4} rho_eff={row['rho_eff']:.3f}  N: hamming={row['ham']}  "
                  f"ML naive={row['naive']}  ML corrected={row['corrected']}")

    print("\n== hamming error floor (prop 3) at rho_eff, rho = 2, random hyperplanes ==")
    for d in [5, 10, 20]:
        for m in [1, 2, 3, 5, 10, 20, 50, 100, math.inf]:
            fl = hamming_floor(rho_eff(2, m), d)
            out["floor"].append(dict(d=d, m=None if m == math.inf else m, floor=fl))
        print(f"d={d}: " + "  ".join(f"m={r['m']}: {r['floor']:.4f}" for r in out["floor"] if r["d"] == d))

    with open("results_estimated.json", "w") as f:
        json.dump(out, f)
