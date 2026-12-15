# Distributed multiclass classification from binary decisions: noiseless case

Simulations for the noiseless part of Papageorgiou, Nomula, Ganesh, Jaggi and Parag, *Fundamental limits of distributed multiclass classification from simple binary decisions*, [arXiv:2607.19334](https://arxiv.org/abs/2607.19334).

## Setup

There are $K$ class centres $x_1, \dots, x_K \sim N(0, I_d)$. Agent $i$ picks a uniformly random direction $w_i$ and reports $\mathrm{sign}(w_i^\top x)$, so class $k$ gets the codeword $(\mathrm{sign}(w_i^\top x_k))_{i \le N}$. The question is how many agents $N$ are needed before all $K$ codewords are distinct with probability at least $1 - \delta$. I use $\delta = 0.1$ throughout.

Two classes $j, k$ are split by a random hyperplane with probability $\theta_{jk}/\pi$, where $\theta_{jk}$ is the angle between them. So the union bound in the proof of Theorem 1 is

$$P(\text{collision}) \le E[M_N] = \binom{K}{2} E\big[(1 - \theta/\pi)^N\big],$$

where $M_N$ is the number of pairs that still share a codeword after $N$ agents.

The equality on the right is exact, so it also works as a check on the simulation (the simulated $E[M_N]$ agrees with it to within 1-3%).

## Running

```
pip install -r requirements.txt
python noiseless.py     # simulations, ~30s, writes results_noiseless.json
python plots.py         # figures
python correction.py    # large-d asymptotics (numerical integration, no simulation)
```

## 1. Agents needed vs dimension

Simulation: 2000 trials for $K \le 32$, 500 for $K = 128$. The table gives the smallest $N$ with $P(\text{collision}) \le 0.1$:

| d | K = 8 | K = 32 | K = 128 |
|---|---|---|---|
| 4 | 20 | 53 | > 80 |
| 8 | 12 | 22 | 36 |
| 16 | 10 | 16 | 23 |
| 32 | 9 | 14 | 19 |
| 64 | 9 | 13 | 18 |
| 128 | 9 | 13 | 17 |
| $\log_2(\binom{K}{2}/\delta)$ | 8.1 | 12.3 | 16.3 |
| $2\log_2 K + \log_2(1/\delta)$ | 9.3 | 13.3 | 17.3 |

![agents vs d](agents_vs_d.png)

- For large $d$ the answer settles at $\lceil \log_2(\binom{K}{2}/\delta) \rceil$. That is just the birthday problem for uniform random $N$-bit strings, since in high dimension each hyperplane splits each pair with probability about 1/2. It sits about one bit below the $2\log_2 K + \log_2(1/\delta)$ in Theorem 1, which is consistent with the lower bound in Theorem 2.
- For small $d$ the number blows up. With $d = 2$ the 80 agents I tried were never enough, even for $K = 8$. This matches the paper's point that $d$ has to grow like $\log K$.
- The union bound is essentially tight once $P(\text{collision})$ is small: the $N$ it predicts matches the simulation in every case except $K=32, d=4$ (56 vs 53), where collisions are still common, and $K=128, d=8$ (35 vs 36), which is within simulation noise for 500 trials.

![collision vs N](collision_vs_N.png)

## 2. How fast does N approach the high-dimensional limit?

Theorem 1 has a correction factor $1 + O(\sqrt{\log(K^2/\delta)/d})$. As far as I can tell, the square root comes from bounding every pair by a worst-case angle. If you average over the angle instead, the first-order term cancels.

For large $d$, $\cos\theta \approx Z/\sqrt{d}$ with $Z \sim N(0,1)$, so $q = 1 - \theta/\pi \approx \tfrac12 + Z/(\pi\sqrt d)$. Expanding $\log q$ to second order and using $E[e^{aZ}] = e^{a^2/2}$ gives

$$\log_2 E[q^N] = -N + \frac{c\,(N^2 - N)}{d} + O(d^{-2}), \qquad c = \frac{2\log_2 e}{\pi^2} \approx 0.292.$$

Setting $\binom{K}{2} E[q^N] = \delta$ and writing $L = \log_2(\binom{K}{2}/\delta)$:

$$N = L + \frac{c\,L(L-1)}{d} + O(d^{-2}).$$

So the excess over the limit decays like $1/d$, not $1/\sqrt d$. I checked this against the exact union bound, computed by integrating against the density of $\cos\theta$, $\propto (1-t^2)^{(d-3)/2}$:

| d | K = 32: $(N/L - 1)$ / prediction | K = 1024: $(N/L - 1)$ / prediction |
|---|---|---|
| 64 | 1.06 | 1.14 |
| 256 | 1.01 | 1.03 |
| 1024 | 1.00 | 1.01 |
| 4096 | 1.00 | 1.00 |

![correction](correction.png)

This is only about the union bound, so it is a statement about the upper bound and not a new theorem. But it suggests the $\sqrt{\cdot}$ in Theorem 1 could be tightened to $\log(K^2/\delta)/d$.

## 3. Random subsets need d of order K

For the random-subsets scheme, a random $\pm 1$ labelling of the centres can only be used if some affine hyperplane separates it. I checked separability with an LP and compared it with Cover's formula (Lemma 1), $p(d, K) = 2^{-(K-1)} \sum_{j=0}^{d} \binom{K-1}{j}$, for $K = 32$ with 300 labellings per point:

| d | 8 | 12 | 14 | 15 | 16 | 18 | 20 | 24 |
|---|---|---|---|---|---|---|---|---|
| LP | 0.007 | 0.123 | 0.353 | 0.500 | 0.663 | 0.870 | 0.943 | 1.000 |
| Cover | 0.005 | 0.141 | 0.360 | 0.500 | 0.640 | 0.859 | 0.965 | 1.000 |

![cover](cover.png)

The transition sits at $d = (K-1)/2$, as in Theorem 3. Random hyperplanes only need $d \approx \log K$ to do just as well, which is the main comparison in the paper.

## Next

- The noisy case (Sections 3 and 4): Hamming vs ML decoding for orthogonal and random hyperplanes.
- Estimated centres: replace $x_k$ by the mean of $n$ samples and see how the error depends on $n$.
