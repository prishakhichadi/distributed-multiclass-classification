# figures from results_estimated.json (run estimated.py first)
import json
import numpy as np
from style import plt, BLUE, ORANGE, GREEN, INK, GREY

R = json.load(open("results_estimated.json"))
cols = {1: BLUE, 3: ORANGE, 10: GREEN}


def clean(v):
    v = np.array(v, dtype=float)
    v[v <= 0] = np.nan
    return v


# estimated centres vs known centres at rho_eff
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, geom in zip(axes, ["orthogonal", "random d=20"]):
    for r in [r for r in R["check"] if r["geom"] == geom]:
        c = cols[r["m"]]
        N = np.arange(1, len(r["ham"]) + 1)
        ax.semilogy(N, clean(r["ref_ham"]), color=c, ls="--", lw=1)
        ax.semilogy(N, clean(r["ref_ml"]), color=c, lw=1.4)
        ax.semilogy(N[1::3], clean(r["ham"])[1::3], "s", ms=4, color=c, mfc="white", mew=1)
        ax.semilogy(N[1::3], clean(r["corrected"])[1::3], "o", ms=4, color=c, mfc="white", mew=1)
    ax.set_title(("orthogonal hyperplanes" if geom == "orthogonal" else "random hyperplanes, d = 20")
                 + r", $\rho = 2$")
    ax.set_xlabel("number of agents $N$")
    ax.set_ylim(5e-4, 1.3)
    ax.set_xlim(0, 41)
axes[0].set_ylabel("P(error)")
for m, c in cols.items():
    axes[0].plot([], [], color=c, label=f"m = {m}")
axes[0].legend(loc="lower left")
axes[1].text(1, 7e-4, "lines: known centres at $\\rho_{eff}$ (solid ML, dashed Hamming)\n"
             "markers: estimated centres (circles ML, squares Hamming)", color=GREY, fontsize=8.5)
fig.savefig("estimated_check.png")

# cost of estimation
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
for rho, c in [(1, BLUE), (2, ORANGE), (4, GREEN)]:
    rs = [r for r in R["agents"] if r["rho"] == rho]
    fin = [r for r in rs if r["m"] is not None and r["corrected"] is not None]
    inf = next(r for r in rs if r["m"] is None)
    a1.semilogx([r["m"] for r in fin], [r["corrected"] for r in fin], "o-", ms=5, color=c, mec="white", mew=0.8)
    a1.axhline(inf["corrected"], color=c, ls=(0, (1, 2)), lw=1)
    a1.text(130, inf["corrected"] + 0.6, rf"$\rho = {rho}$", va="bottom", fontsize=9, color=INK)
a1.set_xlim(0.8, 200)
a1.set_xlabel("training samples per class $m$")
a1.set_ylabel("agents needed for P(error) $\\leq 0.05$ (ML)")
a1.set_title("orthogonal hyperplanes. dotted: known centres")

for d, c in [(5, BLUE), (10, ORANGE), (20, GREEN)]:
    rs = [r for r in R["floor"] if r["d"] == d]
    fin = [r for r in rs if r["m"] is not None]
    inf = next(r for r in rs if r["m"] is None)
    a2.loglog([r["m"] for r in fin], [r["floor"] for r in fin], "o-", ms=5, color=c, mec="white", mew=0.8)
    a2.axhline(inf["floor"], color=c, ls=(0, (1, 2)), lw=1)
    a2.text(130, inf["floor"] * 1.25, f"d = {d}", va="bottom", fontsize=9, color=INK)
a2.set_xlim(0.8, 200)
a2.set_xlabel("training samples per class $m$")
a2.set_ylabel("Hamming error floor ($N \\to \\infty$)")
a2.set_title(r"random hyperplanes, $\rho = 2$. dotted: known centres")
for ax in (a1, a2):
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
fig.savefig("estimated_cost.png")
