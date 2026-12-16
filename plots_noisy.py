# figures from results_noisy.json (run noisy.py first)
import json
import numpy as np
from style import plt, BLUE, ORANGE, GREEN, INK, GREY

R = json.load(open("results_noisy.json"))


def clean(v):
    v = np.array(v, dtype=float)
    v[v <= 0] = np.nan
    return v


# fig 4
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, r in zip(axes, R["orthogonal"]):
    N = np.array(r["N"])
    ax.semilogy(N, clean(r["ham"]), color=BLUE)
    ax.semilogy(N, clean(r["ml"]), color=ORANGE)
    ax.semilogy(N, r["prop1"], color=BLUE, ls=(0, (1, 2)), lw=1.2)
    ax.semilogy(N, r["prop1_ties"], "o", ms=3, color=BLUE, mfc="white", mew=0.8)
    ax.semilogy(N, np.minimum(r["bsc"], 1), color=BLUE, ls="--", lw=1)
    ax.semilogy(N, np.minimum(r["ml_bound"], 1), color=ORANGE, ls="--", lw=1)
    ax.set_title(rf"orthogonal hyperplanes, $\rho = {r['rho']}$")
    ax.set_xlabel("number of agents $N$")
    ax.set_ylim(1e-4, 1.3)
    ax.set_xlim(0, 41)
axes[0].set_ylabel("P(error)")
ax = axes[1]
r = R["orthogonal"][1]
ax.text(27, 0.12, "Hamming", color=INK, fontsize=9)
ax.text(19, 2.5e-3, "ML", color=INK, fontsize=9)
ax.text(31.5, 0.45, "Chernoff bounds\n(dashed)", color=GREY, fontsize=8.5)
axes[0].text(1.5, 2.2e-4, "dotted: prop 1 (ties = errors)\ncircles: prop 1 with random ties",
             color=GREY, fontsize=8.5)
fig.savefig("noisy_orthogonal.png")

# fig 5
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
orth = R["orthogonal"][1]  # rho = 2
for ax, r in zip(axes, R["random"]):
    N = np.array(r["N"])
    ax.semilogy(N, clean(r["ham"]), color=BLUE, label="Hamming")
    ax.semilogy(N, clean(r["pml"]), color=ORANGE, label="pseudo-ML")
    if r["floor"] > 1e-4:
        ax.axhline(r["floor"], color=GREY, ls=(0, (1, 2)), lw=1)
        ax.text(40, r["floor"] * 0.78, "Hamming floor (prop 3)", ha="right", va="top",
                color=GREY, fontsize=8.5)
    if r["d"] == 100:
        ax.semilogy(N, clean(orth["ham"]), color=GREEN, lw=1.2, ls="--", label="orthogonal, Hamming")
    ax.set_title(rf"random hyperplanes, $d = {r['d']}$, $\rho = 2$")
    ax.set_xlabel("number of agents $N$")
    ax.set_ylim(1e-4, 1.3)
    ax.set_xlim(0, 41)
axes[0].set_ylabel("P(error)")
axes[2].legend(loc="lower left")
fig.savefig("noisy_random.png")
