# distributed-multiclass-classification

Simulations for Papageorgiou, Nomula, Ganesh, Jaggi and Parag, *Fundamental limits of distributed multiclass classification from simple binary decisions*, [arXiv:2607.19334](https://arxiv.org/abs/2607.19334), plus a first look at the case where class centres have to be estimated from data.

The setup: $K$ classes with Gaussian centres in $\mathbb{R}^d$, and $N$ agents that each report which side of a hyperplane a point falls on. The question is how many agents you need to tell all the classes apart.

Derivations and figures are in the [notes](note/Khichadi_notes_distributed_classification.pdf).

## What's here

- **Noiseless case.** The main results reproduce. For large $d$ the number of agents settles at $\log_2(\binom{K}{2}/\delta)$ (the birthday bound), and the union bound used in the proof is almost exactly tight. Random subsets need $d \approx K/2$, as in Cover's theorem.
- **High-dimensional correction.** Averaging over the angle instead of taking the worst case, the union bound's correction is $O(1/d)$ rather than $O(1/\sqrt d)$.
- **Noisy case.** The flip probability, Hamming vs ML decoding, the Chernoff bounds and the error floor for random hyperplanes match (pseudo-ML only, not true ML, for random hyperplanes). I also derived Prop. 1 with random tie-breaking, which matches the simulation.
- **Estimated centres.** With $m$ noisy samples per class, the problem is exactly the known-centres one at an effective SNR $\rho_{\text{eff}}^2 = m\rho^4/((m+1)\rho^2 + 1)$. Too few samples raise the Hamming error floor in low dimension, and more agents can't make up for it.

## Running

```
pip install -r requirements.txt
python noiseless.py && python plots.py     # ~30s
python correction.py
python noisy.py && python plots_noisy.py   # ~15s
python estimated.py && python plots_estimated.py   # ~2 min
```

Each script writes a `results_*.json` and the plotting scripts make the figures.

## Next

- Heavy-tailed noise, where the sample mean is a poor estimate of the centre (median-of-means, shrinkage).
- Centres that drift over time, estimated from a sliding window: more samples means less noise but more bias.
