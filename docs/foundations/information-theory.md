# Information Theory

`uncertis.stats.information` (layer 2) measures uncertainty and dependence. It has
three parts:

- Shannon quantities for finite PMFs;
- closed-form differential entropies and Gaussian divergences;
- nearest-neighbour estimators that work directly from samples.

Every function takes `unit="nats"` (natural log, the default) or
`unit="bits"` (base 2). One bit is `log 2 = 0.6931` nats. Every number below
was computed with the library, and the identities are checked in
`tests/test_information_theory.py`.

## 1. Entropy of a finite PMF (EQ-INFO-H-001)

`entropy(p) = -sum p log p`, with `0 log 0 = 0`. A PMF must sum to one
within `1e-9`; it is not silently renormalized.

- `entropy((0.5, 0.25, 0.25), unit="bits")` is exactly `1.5` bits. This is
  the average length of the optimal prefix code `0, 10, 11`.
- A uniform PMF on `n` points has the maximum, `log n`. A point mass has 0.

## 2. Joint, conditional, and mutual information (EQ-INFO-H-002, EQ-INFO-MI-001)

A joint PMF is a table with rows indexing `X` and columns indexing `Y`.
Worked example:

| | `y1` | `y2` | `y3` | `p(x)` |
|---|---|---|---|---|
| `x1` | 0.30 | 0.10 | 0.05 | 0.45 |
| `x2` | 0.05 | 0.20 | 0.30 | 0.55 |
| `p(y)` | 0.35 | 0.30 | 0.35 | |

| Quantity | Call | nats | bits |
|---|---|---|---|
| `H(X)` | `entropy(px)` | 0.68814 | 0.99277 |
| `H(Y)` | `entropy(py)` | 1.09607 | 1.58129 |
| `H(X, Y)` | `joint_entropy(J)` | 1.57410 | 2.27095 |
| `H(Y \| X)` | `conditional_entropy(J)` | 0.88596 | 1.27818 |
| `I(X; Y)` | `mutual_information(J)` | 0.21010 | 0.30311 |

The tests confirm three identities to `1e-14`:

- the chain rule `H(X, Y) = H(X) + H(Y | X)`, here
  `1.57410 = 0.68814 + 0.88596`;
- `I = H(X) + H(Y) - H(X, Y)`;
- symmetry of `I` under transposing the table.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/information-entropy-decomposition-dark.png"><img alt="Three aligned bars splitting H(X), H(Y), and H(X, Y) of a joint table into conditional entropies and mutual information" src="../images/guides/information-entropy-decomposition.png"></picture>

*The mutual information of 0.303 bits is the overlap of `H(X)` and `H(Y)`: knowing `Y` removes 31% of the uncertainty about `X`, and the bottom bar adds `H(X | Y)`, `I` and `H(Y | X)` to `H(X, Y)` by the chain rule.*

For a product table `p(x) p(y)`, `I = 0` and `H(Y | X) = H(Y)`. Mutual
information is never negative. A rounding-level negative sum, which can
occur for an exact product table, is returned as `0`.

## 3. Divergences between PMFs (EQ-INFO-KL-001, EQ-INFO-JS-001)

With `p = (0.5, 0.5)` and `q = (0.9, 0.1)`:

| Quantity | Value (nats) |
|---|---|
| `kl_divergence(p, q)` | 0.51083 |
| `kl_divergence(q, p)` | 0.36806 |
| `cross_entropy(p, q) = H(p) + D(p \|\| q)` | 1.20397 |
| `jensen_shannon_divergence(p, q)` | 0.10175 (0.14679 bits) |

- KL is not symmetric. It is infinite when `q` puts zero mass where `p`
  does not.
- Jensen-Shannon compares both laws to their average. It is symmetric, always
  finite, and at most one bit: `JS((1, 0), (0, 1)) = 1` bit exactly.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/information-kl-asymmetry-dark.png"><img alt="Curves of the two KL divergences and the Jensen-Shannon divergence between a fair coin and a coin with bias q" src="../images/guides/information-kl-asymmetry.png"></picture>

*Against `p = (0.5, 0.5)`, `D(p || q)` grows faster than `D(q || p)` as `q` moves away, because it weights the log ratio by `p`, which keeps mass where `q` has little; at `q = (0.9, 0.1)` they are 0.511 and 0.368 nats, while the symmetric Jensen-Shannon divergence is 0.102.*

## 4. Differential entropy (EQ-INFO-DH-001..005)

For a density, `h(X) = -E[log f(X)]`. Unlike the discrete case, it can be
negative, and it changes under a change of variables.

| Law | Closed form | Value (nats) |
|---|---|---|
| `Normal(mu, 0.7)` | `log(sigma sqrt(2 pi e))` | 1.06226 |
| `Uniform(-1, 0.5)` | `log(b - a)` | 0.40547 |
| `Uniform(0, 0.5)` | `log(b - a)` | -0.69315 |
| `Exponential(2)` | `1 - log lambda` | 0.30685 |
| `Gamma(2.5, rate 1.5)` | `k - log lambda + log Gamma(k) + (1-k) psi(k)` | 1.32448 |
| `Beta(2, 3)` | `log B - (a-1) psi(a) - (b-1) psi(b) + (a+b-2) psi(a+b)` | -0.23491 |
| `LogNormal(0.3, 0.7)` | `mu + log(sigma sqrt(2 pi e))` | 1.36226 |
| `GEV(sigma = 2, xi = -0.2)` | `log sigma + gamma_E (1 + xi) + 1` | 2.15492 |
| `Gumbel(beta = 1.5)` | `log beta + gamma_E + 1` | 1.98268 |
| `GPD(sigma = 1.3, xi = 0.3)` | `log sigma + xi + 1` | 1.56236 |
| `N_2(Sigma = [[1, .5], [.5, 2]])` | `(d log(2 pi e) + log det Sigma)/2` | 3.11768 |

`differential_entropy(law)` accepts the distribution objects listed above.
Each closed form agrees with Simpson integration of `-f log f` to `2e-6`
(`1e-5` for the heavy-tailed GPD). The bivariate normal agrees with a
`0.04`-step grid to `1e-6`.

**Design note.** These are functions in `stats.information`, not new `entropy`
properties on the existing distribution classes. That keeps the change
non-invasive: no existing distribution module was edited. The one exception
is the new `GeneralizedPareto`, which carries an `entropy` property. ADR-0036
records the decision.

## 5. KL divergence between Gaussians (EQ-INFO-KLG-001/002)

```text
D(N(m0, s0^2) || N(m1, s1^2)) = log(s1/s0) + (s0^2 + (m0 - m1)^2)/(2 s1^2) - 1/2
D(N(m0, S0) || N(m1, S1)) = (tr(S1^-1 S0) + (m1-m0)' S1^-1 (m1-m0) - d
                             + log det S1 - log det S0)/2
```

- `kl_normal(0, 1, 1, 2) = log 2 + 2/8 - 1/2 = 0.44315`.
- `kl_normal(2, 0.5, -1, 1.5) = 2.65417`.
- In 2-D, with `m0 = (0, 0)`, `S0 = [[1, .3], [.3, 1]]`, `m1 = (1, -1)` and
  `S1 = [[2, -.4], [-.4, .8]]`: `D(0 || 1) = 0.97948` but
  `D(1 || 0) = 1.86942`.

These match Simpson and grid integration of `p log(p/q)` to `1e-9` (1-D)
and `1e-6` (2-D). With diagonal covariances the multivariate formula reduces
to the sum of univariate terms. The code uses Cholesky solves, not explicit
inverses.

## 6. Estimating entropy and mutual information from samples

When only samples are available, nearest-neighbour distances act as local
density estimates.

**Kozachenko-Leonenko (EQ-INFO-KLE-001).**
`kozachenko_leonenko_entropy(samples, k=3, metric="euclidean")` computes

```text
h = psi(n) - psi(k) + log V_d + (d/n) sum log r_i
```

where `r_i` is the distance from point `i` to its `k`-th neighbour.

**KSG (EQ-INFO-KSG-001).** `ksg_mutual_information(x, y, k=3)` is
algorithm 1 of Kraskov, Stögbauer and Grassberger (2004). It finds the
max-norm radius of the `k`-th joint neighbour, then counts neighbours inside
that radius in each marginal:

```text
I = psi(k) + psi(n) - mean[psi(n_x + 1) + psi(n_y + 1)]
```

Seeded checks against Gaussian closed forms:

| Case | n | Estimate | Closed form |
|---|---|---|---|
| KL entropy, `N(0, 2^2)` | 1000 | 2.0478 | 2.1121 |
| KL entropy, 2-D `rho = 0.6`, `k = 4`, Euclidean | 800 | 2.5559 | 2.6147 |
| KL entropy, same, max norm | 800 | 2.5582 | 2.6147 |
| KSG, `rho = 0.6` | 800 | 0.2294 | `-log(1 - rho^2)/2 = 0.2231` |
| KSG, independent | 800 | -0.0063 | 0 |

Over the eight seeds `0-7` at `n = 400`, drawn as in the test module, the
1-D entropy estimate and the KSG estimate at `rho = 0.6` had mean errors of
about 0.01 nats and standard deviations of about 0.07 nats. The 2-D entropy
estimate (`k = 4`) had a standard deviation of 0.04 nats and a downward bias
of 0.06 nats, and KSG under independence a standard deviation of 0.03 nats.
Scaled by `n^(-1/2)` to the test sample sizes, the test tolerances (0.12 for
entropy, 0.10 and 0.06 for KSG) are 2-4 standard deviations. The seeded
estimates above sit inside them.

**Practical points.**

- The KSG estimate can be slightly negative under independence. It is
  returned as computed, not clipped.
- Duplicated points give a zero radius and raise `ValueError`. These
  estimators are for continuous data; add tiny jitter to discretized data
  only if you understand the bias that adds.
- Both use an exhaustive `O(n^2 d)` neighbour search in pure Python. That
  takes about 0.15 s for `n = 1000` in 1-D on the development machine. A
  k-d tree would be needed for much larger samples.

## 7. Limitations

- No plug-in or bias-corrected (Miller-Madow) entropy estimators for
  discrete *samples*. The discrete functions take PMFs, not counts.
- No Rényi or Tsallis entropies and no transfer entropy. Divergences beyond
  KL and JS (total variation, Hellinger, Bhattacharyya, Rényi, and alpha
  divergences) are covered in section 7 of the
  [optimal transport and information geometry guide](optimal-transport.md).
- Differential entropies are provided for the families listed in section 4
  only. `differential_entropy` raises `TypeError` for any other family, for
  example `Weibull`.

## Common pitfalls

- **Nats by default.** Every function of this guide returns nats unless
  `unit="bits"` is passed; `entropy((0.5, 0.25, 0.25))` is `1.0397` nats, not `1.5`.
- **No silent renormalization.** A PMF that does not sum to one within
  `1e-9` raises `ValueError`; normalize counts yourself.
- **Argument order and orientation.** `kl_divergence(p, q)` is
  `D(p || q)`, which is infinite when `q` is zero where `p` is not. In a
  joint table the rows index `X`, so `conditional_entropy(J)` is
  `H(Y | X)`; the transposed table gives `H(X | Y)`.
- **Standard deviations, not variances.** `kl_normal(mu0, sigma0, mu1,
  sigma1)` takes the scales `sigma`.
- **Differential entropy is not a discrete entropy.** It can be negative
  (`Uniform(0, 0.5)` has `-0.69315` nats) and changes under a change of
  variables; the sample estimators reject duplicated points.

```python
from uncertis.stats.distributions import Uniform
from uncertis.stats.information import (
    conditional_entropy, differential_entropy, entropy, kl_divergence,
    kl_normal,
)

entropy((0.5, 0.25, 0.25))                # 1.0397
entropy((0.5, 0.25, 0.25), unit="bits")   # 1.5
try:
    entropy((0.5, 0.3, 0.3))
except ValueError as error:
    not_normalized = str(error)
not_normalized                            # 'pmf must sum to one'
kl_divergence((0.5, 0.5), (1.0, 0.0)) == float("inf")   # True

table = ((0.30, 0.10, 0.05), (0.05, 0.20, 0.30))
conditional_entropy(table)                # 0.88596, H(Y | X)
conditional_entropy(tuple(zip(*table)))   # 0.47804, H(X | Y)
kl_normal(0.0, 1.0, 1.0, 2.0)             # 0.44315, sigma1 = 2
differential_entropy(Uniform(0.0, 0.5))   # -0.69315
```
