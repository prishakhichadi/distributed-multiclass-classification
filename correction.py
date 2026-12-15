# How fast does the number of agents approach the high-dimensional limit?
#
# Thm 1 gives N <= (2 log2 K + log2(1/delta)) (1 + O(sqrt(log(K^2/delta) / d))).
# The sqrt comes from bounding every pair by the worst-case angle. But the union bound
# only needs the *average* over the angle:
#     E[#colliding pairs] = C(K,2) E[q^N],  q = 1 - theta/pi.
# For large d, cos(theta) = Z/sqrt(d) roughly, so q = 1/2 + Z/(pi sqrt(d)) and the first
# order term averages out. Expanding log(1 + 2Z/(pi sqrt d)) to second order and using
# E[exp(aZ)] = exp(a^2/2),
#     log2 E[q^N] = -N + c (N^2 - N) / d + O(1/d^2),   c = 2 log2(e) / pi^2
# (the N^2 comes from the linear term, the -N from the Z^2 term). With L = log2(C(K,2)/delta)
# the agents needed are N = L + c L (L - 1) / d + O(1/d^2).
# i.e. the correction looks like 1/d, not 1/sqrt(d). Check that numerically here, using the
# exact density of cos(theta) for two independent Gaussian vectors:
#     f(t) ∝ (1 - t^2)^((d-3)/2),  t in (-1, 1).

import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betaln

c = 2 * math.log2(math.e) / math.pi ** 2


def log2_Eq(N, d):
    # log2 E[(1 - arccos(t)/pi)^N]; t is (1-t^2)^((d-3)/2) / B(1/2, (d-1)/2)
    lognorm = betaln(0.5, (d - 1) / 2)
    f = lambda t: math.exp(N * math.log(1 - math.acos(t) / math.pi)
                           + (d - 3) / 2 * math.log1p(-t * t) - lognorm)
    val, _ = quad(f, -1, 1, limit=400, points=[0.0])
    return math.log2(val)


def n_union(K, d, delta):
    # continuous N at which C(K,2) E[q^N] = delta
    target = math.log2(delta / math.comb(K, 2))
    return brentq(lambda N: log2_Eq(N, d) - target, 1, 500)


if __name__ == "__main__":
    delta = 0.1
    rows = []
    for K in [32, 1024]:
        L = math.log2(math.comb(K, 2) / delta)
        print(f"K={K}, L = log2(C(K,2)/delta) = {L:.3f}   (paper's rate 2log2K+log2(1/delta) = {2*math.log2(K)+math.log2(1/delta):.3f})")
        for d in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
            N = n_union(K, d, delta)
            ex = N / L - 1
            pred = c * (L - 1) / d
            rows.append((K, d, N, ex, pred))
            print(f"  d={d:<5} N={N:7.3f}  N/L-1={ex:.4f}  c(L-1)/d={pred:.4f}  ratio={ex/pred:.3f}   "
                  f"d*(N/L-1)={d*ex:6.2f}  sqrt(d)*(N/L-1)={math.sqrt(d)*ex:6.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for K, mk in [(32, "o"), (1024, "s")]:
        r = [x for x in rows if x[0] == K]
        ds = np.array([x[1] for x in r]); ex = np.array([x[3] for x in r]); pr = np.array([x[4] for x in r])
        ax.loglog(ds, ex, mk + "-", label=f"K={K}: union bound, exact")
        ax.loglog(ds, pr, "k:", lw=0.8)
    ds = np.array([16, 4096])
    ax.loglog(ds, 2.0 / np.sqrt(ds), color="gray", lw=0.8, label=r"$\propto d^{-1/2}$ (Thm 1 rate)")
    ax.set_xlabel("d")
    ax.set_ylabel(r"$N/L - 1$")
    ax.set_title(r"Approach to $L=\log_2(\binom{K}{2}/\delta)$; dotted: $c(L-1)/d$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("correction.png", dpi=160)
