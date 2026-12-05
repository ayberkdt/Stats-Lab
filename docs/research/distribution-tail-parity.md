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
| Regimes | three per continuous family (four for the exponential: a rate of 2^-664, about 1e-200, was added so that a lower tail can underflow although its argument does not), four per discrete family (small and large shape, extreme location and scale, near-degenerate probabilities) |
| Records | 1943 (0 dropped by the precision test) |
| Functions | `pdf`/`pmf`, `cdf`, `sf`, `log_pdf`/`log_pmf`, `log_cdf`, `log_sf`, `quantile`, `isf` |
| Evaluation points | mass in the lower or upper tail of 1e-12, 1e-300, 1e-320 (the subnormal band, where a probability keeps only a few digits), 1e-400 and 1e-1000 (beyond the double range), and the median; a point whose root is not a double is skipped; `quantile`/`isf` at p = 1e-300, 1e-12, 1e-6, 0.5, 1-1e-6, 1-1e-12 (exact doubles) |
| Primary oracle | mpmath 1.3.0 at 60 digits, repeated at 90 digits; a record is kept only if the two agree to 45 significant digits. That is precision stability, not accuracy (two runs on the same path agree even when both are wrong), so every continuous inverse also carries the residual of its stored root: `|T(x) - p| / p` at 90 digits, at least 39 digits down for the 257 records, and below 1e-42 plus the rounding of the root to 50 digits, or the generator stops |
| Second library | SciPy 1.14.1 (NumPy 2.2.6), stored beside the mpmath value |
| Generator | `tools/oracles/generate_distribution_tail_oracles.py` (Python 3.12.1), generator version 1, imports nothing from `uncertis`; `--output PATH` writes elsewhere than the fixture |
| Data | `tests/data/distribution_tail_oracles.json` (502 kB; a second run with `--output` to a scratch path gave identical bytes, SHA-256 prefix 657713bf) |
| Test | `tests/test_distribution_tail_parity.py` |

The generator and the test both treat arguments as exact doubles and
probability levels as exact doubles (for a level above one half `1 - p` is
exact in mpmath; below one half `p` itself is used), so the reference is the
value at the double that `uncertis` receives. Evaluation points are found by
the generator's own bisection and Newton iteration; a point whose root is not
a normal or subnormal double (or is 1.0 for the beta law) is skipped, the
search range covering `exp(-746)` to `exp(746)` for the positive and unit
supports.

### Parameter conventions

| Family | `uncertis` parameters | mpmath formula | SciPy call |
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

The minimum LRE per function group and region is declared in the test; the
values were written before any comparison was run, which the repository
history cannot show (the work entered in one commit), so it is a statement and
not evidence (the region is the smaller tail mass of the point:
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
function (records per family: normal 234, lognormal 234, gamma 203, beta 145,
Student t 222, Weibull 203, exponential 252, binomial 192, Poisson 258). The
minimum of 0.0 is `-inf` returned where the exact value is finite; the cells
of the subnormal-band points are 4.8 to 9.0.

| family | pdf/pmf | cdf | sf | log pdf/pmf | log cdf | log sf | quantile | isf |
|---|---|---|---|---|---|---|---|---|
| normal | 13.0 / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 | 15.7 / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 | 15.5 / 15.9 | 15.5 / 15.9 |
| lognormal | 12.8 / 15.9 | 13.1 / 15.9 | 13.1 / 15.9 | 14.1 / 15.8 | **0.0** / 15.8 | **0.0** / 15.8 | 14.3 / 15.5 | 14.3 / 15.6 |
| gamma | 12.2 / 15.7 | 15.5 / 15.9 | 15.2 / 15.9 | 15.0 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 13.7 / 15.5 | 13.8 / 15.6 |
| beta | 13.0 / 15.2 | 15.2 / 15.9 | 15.1 / 15.9 | 14.6 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 13.7 / 15.9 | 14.7 / 15.9 |
| student_t | 14.0 / 15.9 | 13.0 / 15.9 | 13.0 / 15.9 | 13.6 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 13.5 / 15.5 | 13.5 / 15.6 |
| weibull | 12.9 / 15.7 | 15.9 / 15.9 | 13.8 / 15.9 | 15.7 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 14.4 / 15.9 | 15.7 / 15.9 |
| exponential | 13.7 / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 | **0.0** / 15.9 | **0.0** / 15.9 | 15.9 / 15.9 | 15.9 / 15.9 |
| binomial | 12.1 / 13.6 | 13.7 / 15.9 | 13.3 / 15.9 | 13.1 / 15.4 | **0.0** / 15.9 | 13.4 / 15.8 | exact | exact |
| poisson | 12.0 / 15.9 | 15.4 / 15.9 | 15.4 / 15.9 | 12.9 / 15.7 | **0.0** / 15.9 | **0.0** / 15.8 | exact | exact |

By region (minimum / median LRE): plain values 12.2 / 15.93 (bulk), 12.0 /
15.95 (tail), 12.0 / 15.95 (far); logarithms 12.9 / 15.95 (bulk), 13.4 / 15.95
(tail), 0.0 / 15.95 (far); inverses 13.8 / 15.95 (bulk), 14.6 / 15.95 (tail),
13.5 / 15.95 (far). All 96 discrete `quantile`/`isf` records match exactly. All 240 records
whose exact value is positive but below the smallest normal double return zero
or a subnormal for the plain function, and the functions that return the
logarithm of such a value are accurate except for the shortfalls below. Among
passing records the smallest margin over a declared minimum for the plain
values is 0.2 digits in the bulk (12.2 against 12) and 2 digits in the tail
(11.96 against 10); the discrete inverses must match exactly and do.

## Shortfalls

One hundred and three records fall short, all `log_cdf` or `log_sf`. Sixty-seven
return minus infinity where the exact value is finite (LRE 0): the probability
underflows to zero in double precision while its logarithm, about -2302.6 at a
tail mass of 1e-1000 (-6907.8 and -1000 at the two `k = 0` points of the
binomial and Poisson laws, whose masses are about 1e-3000 and 5e-435), is an
ordinary double. Thirty-six, at the 1e-320 level, return a finite value with
LRE 4.8 to 9.0: the probability is subnormal, keeps a few digits, and its
logarithm keeps no more (for example `Exponential(1.0).log_sf(736.8272297580946)`
returns -736.8272408909739 against the exact -736.8272297580946, LRE 7.8, and
`Exponential(1.0).log_sf(744.0)` returns -743.7469247408213 against -744,
LRE about 3.5; the last was run directly and is not in the data).

| Family | `log_sf` / `log_cdf` records | Smallest reproducer | Exact value |
|---|---|---|---|
| exponential | 12 / 2 | `Exponential(1.0).log_sf(1000.0)` returns `-inf` | `-rate * x = -1000` |
| Weibull | 9 / 5 | `Weibull(2.0, 3.0).log_sf(143.95577736564243)` returns `-inf` | `-(x/3)^2 = -2302.585...` |
| gamma | 9 / 5 | `Gamma(2.5, 0.5).log_sf(4627.842213047133)` returns `-inf` | `-2302.585...` |
| lognormal | 9 / 9 | `LogNormal(0.0, 1.0).log_sf(2.747572789052031e29)` returns `-inf`; `LogNormal(-5.0, 3.0).log_cdf(3.248478304353991e-91)` returns `-inf` | `-2302.585...` |
| beta | 3 / 5 | `Beta(100.0, 150.0).log_cdf(1.92482652231599e-11)` returns `-inf` | `-2302.585...` |
| Student t | 8 / 8 | `StudentT(5.0, 0.0, 1.0).log_cdf(-1.5683925590993376e200)` returns `-inf` | `-2302.585...` |
| binomial | 0 / 4 | `Binomial(1000, 0.999).log_cdf(0)` returns `-inf`, while `log_pmf(0)` returns `-6907.755278982136` | `1000 ln 0.001 = -6907.7552789821...` |
| Poisson | 12 / 3 | `Poisson(1000.0).log_cdf(0)` returns `-inf`, while `log_pmf(0)` returns `-1000.0` | `-1000` |

Cause category for all of them: **defect**. The mixins in
`stats/distributions/_base.py` (`ContinuousDistribution.log_cdf`/`log_sf`, lines 292
to 330, and the discrete pair, lines 498 to 527) take the logarithm of the
already-computed `cdf` or `sf` (through `safe_log`), or `log1p` of the
complement, so the result is minus infinity once the probability underflows
and loses digits in the subnormal band. The normal law and the Laplace law
override both methods, Pareto, Rayleigh and generalized Pareto override
`log_sf`, and those overrides pass (normal) or were not part of this data (the
others). No other category applies: there is no definition difference (the
reference is the exact `log F` or `log S`), no conditioning excuse (for the
exponential and Weibull laws the logarithm is the closed form `-rate x` or
`-(x/scale)^shape`, and for the binomial and Poisson laws at `k = 0` it equals
`log_pmf(0)`, which is accurate), and none is unresolved.

The test records each of them with the LRE measured when it was found, asserts
that it still falls short, and fails if its LRE moves by more than half a digit
in either direction, so a repair that returns a finite but wrong value is
noticed as well as a repair that works.

Nothing else fell short. In particular no density, distribution function,
survival function or inverse missed its declared minimum, `1 - cdf` is shown
to be wrong in the upper tail where `sf` is right (negative control), and the
`sf` is positive wherever the exact value is a normal double.

## Known defects outside the covered families

These were found by probing the other families with closed-form values (an
independent review of this work, using mpmath at 50 digits). They are listed
as reproducers only; the data and the test do not cover these families, and
the values below are not asserted anywhere. The cause is the same generic
`log_cdf`/`log_sf`, or an override that handles only one tail.

| Family | Reproducer (returns `-inf`) | Exact value |
|---|---|---|
| Rayleigh | `Rayleigh(1.0).log_cdf(1e-200)` (its `log_sf` is overridden and is fine; `log_cdf(1e-160)` returns -737.5203880715338, against -737.520376939) | -921.727 |
| Gumbel | `Gumbel(0.0, 1.0).log_cdf(-7.0)` | -1096.633 |
| Gumbel | `Gumbel(0.0, 1.0).log_sf(800.0)` | -800.0 |
| logistic | `Logistic(0.0, 1.0).log_cdf(-800.0)` and `log_sf(800.0)` | -800.0 |
| chi-square | `ChiSquare(2).log_sf(2000.0)` | -1000.0 |
| F | `FisherF(1, 200).log_sf(1e10)` | -1775.630 |
| F | `FisherF(200, 5).log_cdf(1e-10)` | -1927.055 |
| geometric | `Geometric(0.5).log_sf(2000)` (support starting at 0) | -1386.988 |
| negative binomial | `NegativeBinomial(5, 0.5).log_sf(5000)` (`log_pmf(5000)` returns -3438.308920366939) | finite |

The reproducers of this table were run again for this note and return the
values stated. `Exponential(1.0).isf(1.0)` and `Rayleigh(1.0).isf(1.0)` return
`-0.0`; that is cosmetic and was fixed with the repair (ADR-0352).

## SciPy as context only

The stored SciPy values are a second opinion, not a target. Against the same
declared minimums SciPy 1.14.1 is below the threshold on 155 of the 1943
records (normal 0, lognormal 0, gamma 25, beta 17, Student t 46, Weibull 11,
exponential 10, binomial 14, Poisson 32) and `uncertis` on 103; the SciPy
shortfalls are mostly `logcdf`/`logsf` in the tails (LRE 4.7 or 0), `logpdf`
values, and some inverses (beta `ppf` and Student t `ppf`/`isf` at
p = 1e-300, and discrete `ppf`/`isf` at the extreme levels, where the
convention was not investigated). SciPy values are read here with the
parameter mapping of the table above, and a discrepancy of this kind may come
from that mapping as well as from SciPy, so none of it is a claim about SciPy.

## What this does not cover

- Other families of the inventory (GEV, Laplace, triangular, truncated and
  mixture laws and the remaining discrete ones) were not generated (the ten
  families added by ADR-0352 are covered, see the last section); the generator is
  structured so that a family is one table entry. The table above lists what
  was seen on seven of them.
- The grid has three or four regimes per family, not five to ten, and one
  point per tail level; it is a preregistered probe, not a certification.
- mpmath's incomplete gamma and beta share their algorithms with no
  `uncertis` code, but they share a library with each other. The independent
  checks are the 60/90 digit agreement (precision stability, not accuracy),
  the residual of every continuous inverse root, the integration of the
  density over the smaller tail for the `cdf` and `sf` records only (agreement
  at least 5 digits at the weakest point; it checks the formulas, not the
  precision), and the exact rational arithmetic for the binomial. An earlier
  version of the generator stopped its Newton iteration after one step for
  roots below 1e-80, leaving five inverse references (Weibull `ppf(1e-300)`,
  gamma `ppf(1e-300)`, `ppf(1e-12)` and `isf(1 - 1e-12)`, beta `ppf(1e-300)`)
  correct to only 36 to 37 digits although both precisions agreed; the exit
  test is now relative, the residual check was added, and the Weibull value
  now equals the closed form `scale (-log1p(-p))^(1/shape)` to all 50 stored
  digits. An independent review recomputed the references at 400 digits by other
  routes and found the rest correct to at least 49 digits.
- The upper-limit form of mpmath's incomplete beta lost all digits in some
  tails during development, which the precision sweep caught; the survival
  function of the beta law and the middle of the Student t law therefore use
  the complementary form `I_x(a, b) = 1 - I_(1-x)(b, a)`, a classical identity
  that was not read from a source.
- Logarithms of values near one are compared to a reference computed with
  `log1p` of the small complement, not with a logarithm of a rounded
  probability.

## After the log-space repair (ADR-0352)

`log_cdf` and `log_sf` take the logarithm of the probability as before while
it is at least 1e-314 (a subnormal number, chosen by measurement, ADR-0352),
and below that evaluate the logarithm without forming the probability. All 103 shortfalls above now meet their declared minimums.
The generator was extended with ten more families (Rayleigh, Gumbel, logistic,
Cauchy, chi-square, F, generalized Pareto, Pareto, geometric, negative
binomial; two regimes each for the continuous laws and three each for the two
discrete ones, at the same tail levels as before) and the file now holds 3278
records, the first 1943 byte for byte as before. Against the new file the
previous code falls short on 173 records (103 of the old ones and 70 of the
new families) and the repaired code on 4: the `log_pdf` of Cauchy(0, 1e-300)
at |x| = 3.2e19 (returns minus infinity, exact value -781.73, because
`(x - loc) / scale` overflows) and the `pmf` of the negative binomial law with
1000 successes at two points (LRE 11.7 and 11.8 against a minimum of 12). Those
four are listed in `KNOWN_SHORTFALLS`.
