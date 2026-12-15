# figures from results_noiseless.json (run noiseless.py first)
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results_noiseless.json"))
delta = R["delta"]
H = R["hyperplanes"]

# 1. P(collision) vs N, K = 32: simulation vs union bound
fig, ax = plt.subplots(figsize=(5.2, 4))
for r in [r for r in H if r["K"] == 32 and r["d"] in (4, 8, 16, 64)]:
    N = np.arange(len(r["p_coll"]))
    l, = ax.semilogy(N, np.maximum(r["p_coll"], 1e-4), "-", label=f"d={r['d']}")
    ax.semilogy(N, np.minimum(r["union"], 1), "--", color=l.get_color(), lw=0.8)
ax.axhline(delta, color="gray", lw=0.6)
ax.set_ylim(1e-3, 1.5)
ax.set_xlim(0, 60)
ax.set_xlabel("number of agents N")
ax.set_ylabel("P(some codewords collide)")
ax.set_title("K = 32: simulation (solid) vs union bound (dashed)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("collision_vs_N.png", dpi=160)

# 2. agents needed vs d
fig, ax = plt.subplots(figsize=(5.2, 4))
for K, mk in [(8, "o"), (32, "s"), (128, "^")]:
    rs = [r for r in H if r["K"] == K and r["n_sim"] is not None]
    l, = ax.semilogx([r["d"] for r in rs], [r["n_sim"] for r in rs], mk + "-", label=f"K={K}")
    L = math.log2(math.comb(K, 2) / delta)
    ax.axhline(L, color=l.get_color(), ls=":", lw=0.8)
ax.set_xlabel("dimension d")
ax.set_ylabel(r"agents needed for P(collision) $\leq$ 0.1")
ax.set_title(r"dotted: $\log_2(\binom{K}{2}/\delta)$")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("agents_vs_d.png", dpi=160)

# 3. Cover's theorem
C = R["cover"]
fig, ax = plt.subplots(figsize=(5.2, 4))
ds = np.arange(1, 32)
K = 32
ax.plot(ds, [sum(math.comb(K - 1, j) for j in range(d + 1)) / 2 ** (K - 1) for d in ds], "k-", lw=1, label="Cover's formula")
ax.plot([c["d"] for c in C], [c["empirical"] for c in C], "o", label="LP check (300 labellings)")
ax.axvline((K - 1) / 2, color="gray", lw=0.6)
ax.set_xlabel("dimension d")
ax.set_ylabel("P(random labelling is separable)")
ax.set_title("Random subsets, K = 32: usable only once d ~ (K-1)/2")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("cover.png", dpi=160)
