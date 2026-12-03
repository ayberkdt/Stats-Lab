# Distribution tail parity

This note records how the density, distribution, survival, logarithmic and
inverse functions of nine public distribution families compare with
high-precision references in the bulk and in both tails, what was measured, and
every case that falls short of its declared minimum. The decision record is
ADR-0349. Nothing in the library changed: the work adds a reference generator,
a data file and a test.

## What was compared

| Item | Value |
|---|---|
| Families | normal, lognormal, gamma, beta, Student t, Weibull, exponential, binomial, Poisson |
| Regimes | three per continuous family, four per discrete family (small and large shape, extreme location and scale, near-degenerate probabilities) |
| Records | 1385 (1385 kept, 0 dropped by the precision test) |
| Functions | `pdf`/`pmf`, `cdf`, `sf`, `log_pdf`/`log_pmf`, `log_cdf`, `log_sf`, `quantile`, `isf` |
| Evaluation points | mass in the lower or upper tail of 1e-300, 1e-12, 1e-1000 (beyond the double range) and the median; `quantile`/`isf` at p = 1e-300, 1e-12, 1e-6, 0.5, 1-1e-6, 1-1e-12 (exact doubles) |
| Primary oracle | mpmath 1.3.0 at 60 digits, repeated at 90 digits; a record is kept only if the two agree to 45 significant digits |
| Second library | SciPy 1.14.1 (NumPy 2.2.6), stored beside the mpmath value |
| Generator | `tools/oracles/generate_distribution_tail_oracles.py` (Python 3.12.1), generator version 1, imports nothing from `probstat` |
| Data | `tests/data/distribution_tail_oracles.json` (351 kB; regenerating gives the same bytes, SHA-256 prefix 84581d1b) |
| Test | `tests/test_distribution_tail_parity.py` |

The generator and the test both treat arguments as exact doubles and
probability levels as exact doubles (`1 - p` is exact in mpmath), so the
reference is the value at the double that `probstat` receives.

### Parameter conventions

| Family | `probstat` parameters | mpmath formula | SciPy call |
|---|---|---|---|
| normal | `mu`, `sigma` | `erfc` of `(x - mu)/(sigma sqrt 2)` | `norm(loc=mu, scale=sigma)` |
| lognormal | `mu`, `sigma` of `log X` | normal law of `log x` | `lognorm(s=sigma, scale=exp(mu))` |
| gamma | `shape`, `rate` | regularized incomplete gamma of `rate x` | `gamma(a=shape, scale=1/rate)` |
| beta | `alpha`, `beta` | regularized incomplete beta (`I_(1-x)(b, a)` for the survival function) | `beta(alpha, beta)` |
| Student t | `nu`, `mu`, `sigma` | incomplete beta of `nu/(nu + z^2)`, `z = (x-mu)/sigma` | `t(df=nu, loc=mu, scale=sigma)` |
| Weibull | `shape`, `scale` | `exp(-(x/scale)^shape)` | `weibull_min(c=shape, scale=scale)` |
| exponential | `rate` | `exp(-rate x)` | `expon(scale=1/rate)` |
| binomial | `n`, `p` | exact rational sum of `C(n,k) p^k (1-p)^(n-k)` with `p` as the exact double | `binom(n, p)` |
| Poisson | `lam` | direct sum of `exp(-lam) lam^k / k!` terms at working precision | `poisson(lam)` |

Discrete `quantile(p)` is the smallest `k` with `F(k) >= p` and `isf(q)` is the
smallest `k` with `S(k) <= q`; the stored value is the integer found in the
exact (binomial) or 60/90-digit (Poisson) table, and a level that ties with a
table entry within 1e-40 would be dropped (none was). The gamma, lognormal and
exponential SciPy calls use `scale = 1/rate` or `exp(mu)` evaluated in
doubles; every gamma and exponential rate used is a power of two, so those
conversions are exact, and the lognormal `exp(mu)` carries a rounding of about
1e-16 that SciPy inherits.

## How a record is judged

The log relative error is `LRE = -log10(|x - r| / |r|)` against the exact
decimal reference `r`, capped at 15.95 (a correctly rounded double has about
15.95). When `|r|` is zero or below the smallest normal double the absolute
error is used, because a relative error is not meaningful there. Discrete
`quantile`/`isf` results are integers and must match exactly.

The minimum LRE per function group and region was declared in the test before
the first comparison (the region is the smaller tail mass of the point:
`bulk` at least 1e-3, `tail` down to 1e-100, `far` below; for `quantile`/`isf`
the smaller of `p` and `1 - p`: `bulk` above 1e-6, `tail` above 1e-12, `far`
otherwise):

| Group | bulk | tail | far |
|---|---|---|---|
| `pdf`, `pmf`, `cdf`, `sf` | 12 | 10 | 8 |
| `log_pdf`, `log_pmf`, `log_cdf`, `log_sf` | 12 | 10 | 10 |
| `quantile`, `isf` (continuous) | 12 | 10 | 8 |

## Result by family and function

Each cell is the minimum / median LRE over the records of that family and
function (records per family: normal 162, lognormal 156, gamma 143, beta 109,
Student t 150, Weibull 143, exponential 144, binomial 180, Poisson 198).

| family | pdf/pmf | cdf | sf | log pdf/pmf | log cdf | log sf | quantile | isf |
|---|---|---|---|---|---|---|---|---|
| normal | 13.0 / 15.3 | 15.9 / 15.9 | 15.9 / 15.9 | 15.7 / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 | 15.5 / 15.9 | 15.5 / 15.9 |
| lognormal | 12.8 / 15.4 | 13.1 / 15.9 | 13.1 / 15.9 | 14.1 / 15.8 | **0.0** / 15.8 | **0.0** / 15.8 | 14.3 / 15.5 | 14.3 / 15.6 |
| gamma | 12.2 / 14.8 | 15.5 / 15.9 | 15.2 / 15.9 | 15.0 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 13.7 / 15.5 | 13.8 / 15.6 |
| beta | 13.0 / 14.7 | 15.2 / 15.9 | 15.1 / 15.9 | 14.6 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 13.7 / 15.9 | 14.7 / 15.9 |
| Student t | 14.0 / 15.9 | 13.0 / 15.9 | 13.0 / 15.9 | 13.6 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 13.5 / 15.5 | 13.5 / 15.6 |
| Weibull | 12.9 / 15.3 | 15.9 / 15.9 | 13.8 / 15.9 | 15.7 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 14.4 / 15.9 | 15.7 / 15.9 |
| exponential | 13.7 / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 | **0.0** / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 |
| binomial | 12.1 / 13.3 | 13.7 / 15.9 | 13.3 / 15.9 | 13.1 / 15.5 | **0.0** / 15.9 | 13.4 / 15.6 | exact | exact |
| Poisson | 12.0 / 13.8 | 15.4 / 15.9 | 15.4 / 15.9 | 12.9 / 15.5 | **0.0** / 15.8 | **0.0** / 15.8 | exact | exact |

By region (minimum / median LRE): plain values 12.2 / 15.93 (bulk), 12.0 /
15.95 (tail), 12.0 / 15.95 (far); logarithms 12.9 / 15.95 (bulk), 13.4 / 15.95
(tail), 0.0 / 15.95 (far); inverses 13.8 / 15.95 (bulk), 14.6 / 15.95 (tail),
13.5 / 15.95 (far). All 96 discrete `quantile`/`isf` records match exactly. All 78 records
whose exact value is positive but below the smallest normal double return zero
or a subnormal for the plain function, and the functions that return the
logarithm of such a value are accurate except for the shortfalls below. Among
passing records the smallest margin over a declared minimum for the plain
values is 0.2 digits in the bulk (12.2 against 12) and 2 digits in the tail
(11.96 against 10); the discrete inverses must match exactly and do.

## Shortfalls

Twenty-nine records fall short, all `log_cdf` or `log_sf`, all returning minus
infinity where the exact value is finite (LRE 0). Each is a point at which the
probability itself underflows to zero in double precision (the generated
points have a tail mass of about 1e-1000, the discrete ones the integer
nearest that level, and the two `k = 0` points of the binomial and Poisson
laws have masses of about 1e-3000 and 5e-435) while its logarithm, about
-2302.6 (or -6907.8 and -1000 at the two `k = 0` points), is an ordinary
double.

| Family | Function | Records | Smallest reproducer | Exact value |
|---|---|---|---|---|
| exponential | `log_sf` | 3 | `Exponential(1.0).log_sf(1000.0)` returns `-inf` | `-rate * x = -1000` |
| Weibull | `log_sf`, `log_cdf` | 3, 1 | `Weibull(2.0, 3.0).log_sf(143.95577736564243)` returns `-inf` | `-(x/3)^2 = -2302.585...` |
| gamma | `log_sf`, `log_cdf` | 3, 1 | `Gamma(2.5, 0.5).log_sf(4627.842213047133)` returns `-inf` | `-2302.585...` (record DT-0395) |
| lognormal | `log_sf`, `log_cdf` | 3, 2 | `LogNormal(0.0, 1.0).log_sf(2.747572789052031e29)` returns `-inf` | `-2302.585...` |
| beta | `log_sf`, `log_cdf` | 1, 1 | `Beta(100.0, 150.0).log_cdf(1.92482652231599e-11)` returns `-inf` | `-2302.585...` |
| Student t | `log_sf`, `log_cdf` | 2, 2 | `StudentT(5.0, 0.0, 1.0).log_cdf(-1.5683925590993376e200)` returns `-inf` | `-2302.585...` |
| binomial | `log_cdf` | 2 | `Binomial(1000, 0.999).log_cdf(0)` returns `-inf`, while `log_pmf(0)` returns `-6907.755278982136` | `1000 ln 0.001 = -6907.7552789821...` |
| Poisson | `log_cdf`, `log_sf` | 1, 4 | `Poisson(1000.0).log_cdf(0)` returns `-inf`, while `log_pmf(0)` returns `-1000.0` | `-1000` |

Cause category for all twenty-nine: **defect**. The mixins in
`distributions/_base.py` (`ContinuousDistribution.log_cdf`/`log_sf`, lines 292
to 330, and the discrete pair, lines 498 to 527) take the logarithm of the
already-computed `cdf` or `sf` (through `safe_log`), or `log1p` of the
complement, so the result is minus infinity once the probability underflows.
The normal law and the Laplace law override both methods, Pareto, Rayleigh and
generalized Pareto override `log_sf`, and those overrides pass (normal) or
were not part of this data (the others). No other category applies: there is
no definition difference (the reference is the exact `log F` or `log S`), no
conditioning excuse (for the exponential and Weibull laws the logarithm is
the closed form `-rate x` or `-(x/scale)^shape`, and for the binomial and
Poisson laws at `k = 0` it equals `log_pmf(0)`, which is accurate), and none is
unresolved.

Nothing else fell short. In particular no density, distribution function,
survival function or inverse missed its declared minimum, `1 - cdf` is shown
to be wrong in the upper tail where `sf` is right (negative control), and the
`sf` is positive wherever the exact value is a normal double.

## SciPy as context only

The stored SciPy values are a second opinion, not a target. Against the same
declared minimums SciPy 1.14.1 is below the threshold on 103 of the 1385
records (normal 0, lognormal 0, gamma 15, beta 11, Student t 30, Weibull 7,
exponential 6, binomial 12, Poisson 22) and `probstat` on 29; the SciPy
shortfalls are mostly `logcdf`/`logsf` in the tails (LRE 4.7 or 0), four
`logpdf` values, and some inverses (beta `ppf` and Student t `ppf`/`isf` at
p = 1e-300, and discrete `ppf`/`isf` at the extreme levels, where the
convention was not investigated). SciPy
values are read here with the parameter mapping of the table above, and a
discrepancy of this kind may come from that mapping as well as from SciPy, so
none of it is a claim about SciPy.

## What this does not cover

- Other families of the inventory (Cauchy, chi-square, F, Gumbel, GEV, GPD,
  Laplace, logistic, Pareto, Rayleigh, triangular, truncated and mixture laws
  and the remaining discrete ones) were not generated; the generator is
  structured so that a family is one table entry.
- The grid has three or four regimes per family, not five to ten, and one
  point per tail level; it is a preregistered probe, not a certification.
- mpmath's incomplete gamma and beta share their algorithms with no
  `probstat` code, but they share a library with each other. The independent
  checks are the 60/90 digit agreement, the integration of the density over
  the smaller tail (agreement at least 5 digits for every continuous record;
  the check is a formula check, not a precision check), and the exact
  rational arithmetic for the binomial. The upper-limit form of mpmath's
  incomplete beta lost all digits in some tails during development, which the
  precision sweep caught; the survival function of the beta law and the
  middle of the Student t law therefore use the complementary form.
- Logarithms of values near one are compared to a reference computed with
  `log1p` of the small complement, not with a logarithm of a rounded
  probability.
