# distributed-multiclass-classification

Simulations for Papageorgiou, Nomula, Ganesh, Jaggi and Parag, *Fundamental limits of distributed multiclass classification from simple binary decisions*, [arXiv:2607.19334](https://arxiv.org/abs/2607.19334).

## Setup

There are $K$ class centres $x_1, \dots, x_K \sim N(0, I_d)$. Agent $i$ picks a uniformly random direction $w_i$ and reports $\mathrm{sign}(w_i^\top x)$, so class $k$ gets the codeword $(\mathrm{sign}(w_i^\top x_k))_{i \le N}$. The question is how many agents $N$ are needed before all $K$ codewords are distinct with probability at least $1 - \delta$. I use $\delta = 0.1$ throughout.

Two classes $j, k$ are split by a random hyperplane with probability $\theta_{jk}/\pi$, where $\theta_{jk}$ is the angle between them. So the union bound in the proof of Theorem 1 is

$$P(\text{collision}) \le E[M_N] = \binom{K}{2} E\big[(1 - \theta/\pi)^N\big],$$

where $M_N$ is the number of pairs that still share a codeword after $N$ agents.

The equality on the right is exact, so it's also a useful check on the simulation (simulated $E[M_N]$ is within 1-3% of it).

## Running

```
pip install -r requirements.txt
python noiseless.py     # simulations, ~30s, writes results_noiseless.json
python plots.py         # figures
python correction.py    # large-d asymptotics (numerical integration, no simulation)
python noisy.py         # noisy case, ~15s, writes results_noisy.json
python plots_noisy.py
python estimated.py     # estimated centres, ~2 min, writes results_estimated.json
python plots_estimated.py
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

- For large $d$ the answer settles at $\lceil \log_2(\binom{K}{2}/\delta) \rceil$. That's just the birthday problem for uniform random $N$-bit strings, since in high dimension each hyperplane splits each pair with probability about 1/2. It's about one bit below the $2\log_2 K + \log_2(1/\delta)$ in Theorem 1, which is consistent with the lower bound in Theorem 2.
- For small $d$ the number blows up. With $d = 2$, 80 agents weren't enough even for $K = 8$. This fits the paper's point that $d$ has to grow like $\log K$.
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

This is only for the union bound, so it doesn't say anything new about the true $N$. But it does suggest the $\sqrt{\cdot}$ in Theorem 1 could be tightened to $\log(K^2/\delta)/d$.

## 3. Random subsets need d of order K

For the random-subsets scheme, a random $\pm 1$ labelling of the centres can only be used if some affine hyperplane separates it. I checked separability with an LP and compared it with Cover's formula (Lemma 1), $p(d, K) = 2^{-(K-1)} \sum_{j=0}^{d} \binom{K-1}{j}$, for $K = 32$ with 300 labellings per point:

| d | 8 | 12 | 14 | 15 | 16 | 18 | 20 | 24 |
|---|---|---|---|---|---|---|---|---|
| LP | 0.007 | 0.123 | 0.353 | 0.500 | 0.663 | 0.870 | 0.943 | 1.000 |
| Cover | 0.005 | 0.141 | 0.360 | 0.500 | 0.640 | 0.859 | 0.965 | 1.000 |

![cover](cover.png)

The transition sits at $d = (K-1)/2$, as in Theorem 3. Random hyperplanes only need $d \approx \log K$, which is the main comparison in the paper.

## 4. Noisy case

Now the test point is $y = x_a + z$ with $z \sim N(0, \sigma^2 I_d)$ and the centres are $N(0, \tau^2 I_d)$, so only $\rho = \tau/\sigma$ matters. I use $\sigma = 1$, $\tau = \rho$, $K = 32$ and $10^4$ trials. Both decoders are compared: Hamming (closest codeword, random tie-breaking) and ML, which weights each bit by how likely it is to have flipped, $p_{m,i} = Q(|u_i^\top x_m|/\sigma)$.

**Flip probability (Lemma 3).** Simulated vs $p = \frac{1}{\pi}\arctan(1/\rho)$:

| $\rho$ | 0.1 | 0.5 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|
| formula | 0.468 | 0.352 | 0.250 | 0.148 | 0.063 | 0.032 |
| simulated | 0.468 | 0.353 | 0.250 | 0.148 | 0.063 | 0.032 |

**Orthogonal hyperplanes (Fig. 4).** With orthonormal $u_i$ the projections are i.i.d. Gaussians, so $d$ doesn't matter.

![noisy orthogonal](noisy_orthogonal.png)

- ML is a lot better than Hamming. At $\rho = 2$, $N = 20$ it's 0.017 vs 0.11.
- Both Chernoff bounds (Theorems 6 and 7) hold, but they're loose, as the paper says.
- Prop. 1 sits a bit above the Hamming simulation because it counts ties as errors. If you break ties at random instead, each of the $K-1$ wrong classes is further away with probability $a$ and tied with probability $f$ (both from $\text{Bin}(N, \tfrac12)$), and

$$P(\text{correct} \mid r \text{ flips}) = \sum_{j} \binom{K-1}{j} \frac{f^j a^{K-1-j}}{j+1} = \frac{(a+f)^K - a^K}{K f}.$$

  This matches the simulation to within noise (circles in the plot). For example, at $\rho = 1$, $N = 10$: 0.668 vs 0.665 simulated, while Prop. 1 gives 0.761.

**Random hyperplanes (Fig. 5)**, $\rho = 2$. Here I use the paper's pseudo-ML, which is the same product formula with the realised $p_{m,i}$. True ML needs Gaussian orthant probabilities, so I haven't done it yet.

![noisy random](noisy_random.png)

- At $d = 5$ both decoders flatten out. Hamming is heading for the floor from Prop. 3, $P_e^\infty = 0.28$. More agents can't fix this, because with only 5 dimensions the noise often lands $y$ closer in angle to another centre.
- At $d = 20$ the floor is already $3 \times 10^{-4}$, and by $d = 100$ it's zero to the precision I computed.
- At $d = 100$ random hyperplanes behave almost exactly like orthogonal ones (green dashed vs blue), which is Lemma 5.

## 5. Estimated centres

This is the first open question in the paper's conclusion. In practice nobody gives you $x_k$. You get $m$ labelled samples per class, $x_k + e_{kj}$ with $e_{kj} \sim N(0, \sigma^2 I_d)$ (the same noise as test points), and the codewords are built from the sample means

$$\hat x_k = \frac{1}{m}\sum_{j=1}^m (x_k + e_{kj}) = x_k + \bar e_k, \qquad \bar e_k \sim N(0, \tfrac{\sigma^2}{m} I_d).$$

**Reduction to known centres.** The decoder only knows $\hat x_a$, so look at the test point $y = x_a + z$ given $\hat x_a$. Everything is jointly Gaussian, so

$$y \mid \hat x_a \sim N\big(\lambda \hat x_a,\ \sigma_{\text{eff}}^2 I_d\big), \qquad \lambda = \frac{\tau^2}{\tau^2 + \sigma^2/m}, \qquad \sigma_{\text{eff}}^2 = \sigma^2 + \frac{\tau^2 \sigma^2}{m\tau^2 + \sigma^2}.$$

All hyperplanes go through the origin, so the factor $\lambda$ doesn't change any codeword. The other estimates $\hat x_b$ are i.i.d. $N(0, (\tau^2 + \sigma^2/m) I_d)$ and independent of $(\hat x_a, y)$. So this is exactly the known-centres problem, with centres $\lambda \hat x_k$ and noise $\sigma_{\text{eff}}$. The effective SNR is

$$\rho_{\text{eff}}^2 = \frac{\lambda^2(\tau^2 + \sigma^2/m)}{\sigma_{\text{eff}}^2} = \frac{m\rho^4}{(m+1)\rho^2 + 1}.$$

This holds for any choice of hyperplanes $U$, so every result above carries over with $\rho \to \rho_{\text{eff}}$. For example, Theorem 7 becomes: $N \geq \log\frac{K-1}{\delta} / E_{ML}(\rho_{\text{eff}})$ agents are enough. Some values at $\rho = 2$: $\rho_{\text{eff}} = 1.33$ for $m = 1$, $1.68$ for $m = 3$, $1.89$ for $m = 10$.

One catch is ML decoding. The correct likelihood uses $p_{k,i} = Q(\lambda |u_i^\top \hat x_k| / \sigma_{\text{eff}})$. Plugging the estimates straight in, $Q(|u_i^\top \hat x_k|/\sigma)$, gives a mismatched decoder.

**Simulation.** I simulated the actual procedure (true centres, $m$ samples each, codewords from the means, test points around the true centre) and compared it with known centres at $\rho_{\text{eff}}$, using $2 \times 10^4$ trials:

![estimated check](estimated_check.png)

They agree to within simulation noise, for both orthogonal hyperplanes and random hyperplanes with $d = 20$. For example, at $m = 1$, $N = 20$ (orthogonal), Hamming gives 0.269 vs 0.262 and corrected ML gives 0.094 vs 0.092. The naive plug-in ML is only slightly worse (0.101 here), and costs at most one extra agent in every case I tried.

**How many samples?** Two things change:

![estimated cost](estimated_cost.png)

- *Agents* (left, orthogonal hyperplanes, ML, $P_e \le 0.05$). The extra agents fall off roughly like $1/m$. At $\rho = 2$: 24 agents for $m = 1$, 17 for $m = 10$, 16 with known centres. At $\rho = 1$, $m = 1$ doesn't get to 5% even with 80 agents. A simple rule from the formula: $\rho_{\text{eff}}^2 \ge 0.9\rho^2$ once $m \ge 9(1 + 1/\rho^2)$, so about 11 samples per class at $\rho = 2$.
- *Error floor* (right, random hyperplanes). In low dimension the Hamming error doesn't go to 0 as $N \to \infty$ (Prop. 3), and estimation pushes that floor up, which no number of agents can fix. At $d = 20$, the floor is 1% with $m = 1$ vs about 0.02% with known centres. At $d = 10$ it's 15% vs 3%. So for a target $\delta$ you need $m$ large enough that $P_e^\infty(\rho_{\text{eff}}(m), d) < \delta$, not just enough agents.

Caveats: this assumes training samples have the same isotropic Gaussian noise as test points, and the same $m$ for every class. It also needs the Gaussian prior on the centres, which is where $\lambda$ comes from.

## Next

- True ML for random hyperplanes at $d = 5$, where the paper says pseudo-ML starts to differ.
- Heavy-tailed noise, where the sample mean is a poor estimate of the centre (median-of-means, shrinkage).
- Centres that drift over time, estimated from a sliding window: more samples means less noise but more bias.
- Different $m$ per class, and training noise different from test noise.
