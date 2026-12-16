# figures from results_noiseless.json (run noiseless.py first)
import json
import math
import numpy as np
from style import plt, BLUE, ORANGE, GREEN, YELLOW, INK, GREY

R = json.load(open("results_noiseless.json"))
delta = R["delta"]
H = R["hyperplanes"]

# 1. P(collision) vs N for K = 32, simulation vs union bound
fig, ax = plt.subplots(figsize=(5.6, 4))
# where to write each label (picked by hand so they don't overlap)
spots = {4: (44, 0.32), 8: (40, 9e-3), 16: (27.5, 1.6e-3), 64: (7.2, 3e-3)}
for d, col in [(4, BLUE), (8, ORANGE), (16, GREEN), (64, YELLOW)]:
    r = next(r for r in H if r["K"] == 32 and r["d"] == d)
    N = np.arange(len(r["p_coll"]))
    p = np.array(r["p_coll"])
    p[p == 0] = np.nan  # log scale, stop the line instead of dropping to 0
    ax.semilogy(N, p, color=col)
    ax.semilogy(N, np.minimum(r["union"], 1), "--", color=col, lw=1, alpha=0.8)
    n = r["n_sim"]
    ax.plot([n], [r["p_coll"][n]], "o", ms=4, color=col, mec="white", mew=0.8, zorder=5)
    ax.text(*spots[d], f"d = {d}\nN = {n}", fontsize=9, color=INK, linespacing=1.1)
ax.axhline(delta, color=GREY, lw=0.8, ls=(0, (1, 2)))
ax.text(0.5, delta * 1.12, r"$\delta = 0.1$", va="bottom", color=GREY, fontsize=9)
ax.set_ylim(1e-3, 1.6)
ax.set_xlim(0, 60)
ax.set_xlabel("number of agents $N$")
ax.set_ylabel("P(two classes share a codeword)")
ax.set_title("K = 32 classes. solid: simulation, dashed: union bound\ndots: first N with P(collision) below 0.1", fontsize=10)
fig.savefig("collision_vs_N.png")

# 2. agents needed vs d
fig, ax = plt.subplots(figsize=(5.6, 4))
for K, col, mk in [(8, BLUE, "o"), (32, ORANGE, "s"), (128, GREEN, "^")]:
    rs = [r for r in H if r["K"] == K and r["n_sim"] is not None]
    ds = [r["d"] for r in rs]
    ns = [r["n_sim"] for r in rs]
    ax.semilogx(ds, ns, "-", marker=mk, ms=5, color=col, mec="white", mew=0.8)
    L = math.log2(math.comb(K, 2) / delta)
    ax.axhline(L, color=col, ls=(0, (1, 2)), lw=1)
    ax.annotate(f"K = {K}", (ds[-1], ns[-1]), xytext=(7, 2), textcoords="offset points",
                va="center", fontsize=9, color=INK)
ax.text(16, 45, "dotted lines: birthday limit\n" + r"$\log_2\binom{K}{2}/\delta$ for each K", fontsize=9, color=GREY)
ax.set_xticks([4, 8, 16, 32, 64, 128])
ax.set_xticklabels([4, 8, 16, 32, 64, 128])
ax.set_xlim(3.5, 200)
ax.set_xlabel("dimension $d$")
ax.set_ylabel(r"agents needed for P(collision) $\leq 0.1$")
ax.set_title("Agents needed drops to the birthday limit by d ~ 64")
fig.savefig("agents_vs_d.png")

# 3. Cover's theorem
C = R["cover"]
K = 32
fig, ax = plt.subplots(figsize=(5.6, 4))
ds = np.linspace(1, 31, 31).astype(int)
ax.plot(ds, [sum(math.comb(K - 1, j) for j in range(d + 1)) / 2 ** (K - 1) for d in ds],
        color=INK, lw=1.2, label="Cover's formula")
ax.plot([c["d"] for c in C], [c["empirical"] for c in C], "o", ms=6, color=BLUE,
        mec="white", mew=0.8, label="LP, 300 random labellings")
ax.axvline((K - 1) / 2, color=GREY, lw=0.8, ls=(0, (1, 2)))
ax.annotate(r"$d = (K-1)/2$", ((K - 1) / 2, 0.08), xytext=(5, 0), textcoords="offset points",
            fontsize=9, color=GREY)
ax.set_xlim(0, 32)
ax.set_xlabel("dimension $d$")
ax.set_ylabel("P(random labelling is separable)")
ax.set_title("Random subsets (K = 32) need d of order K")
ax.legend(loc="upper left")
fig.savefig("cover.png")
