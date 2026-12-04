# ADR-0352: Log-space tails for `log_cdf` and `log_sf`

- Status: Accepted
- Date: 2026-12-04

## Context

ADR-0349 compared the distribution functions with stored 50-digit references
and found 103 records, all `log_cdf` or `log_sf`, below their declared
minimums: where the probability itself underflows (or is subnormal) while its
logarithm is an ordinary double, the generic methods took the logarithm of
`cdf` or `sf` and returned `-inf` or a few digits.
`Exponential(1.0).log_sf(1000.0)` is `-inf` (exact -1000),
`Poisson(1000.0).log_cdf(0)` is `-inf` while `log_pmf(0)` is -1000, and
`Exponential(1.0).log_sf(744.0)` is -743.7469 (exact -744). A review of that
work found the same defect in the Rayleigh, Gumbel, logistic, chi-square, F,
geometric, negative binomial, generalized Pareto (extreme scale), Pareto
(shape 1e-300) and Cauchy (scale 1e-300) laws, which the stored data did not
cover.

No published method is implemented. The formulas below are classical (the
cumulative-hazard identities, the softplus form, the series and the continued
fractions of the incomplete gamma and beta functions, the sum of a geometric
tail); they were not read from a source in this change, and the equation
records say so. The evidence for them is the comparison with the stored
references.

## Decision

1. **Switch rule.** The generic `log_cdf` and `log_sf` of both base classes
   run the old code unchanged (the logarithm of the probability, or `log1p` of
   the minus other tail above one half) unless the probability they just
   computed is below `LOG_TAIL_SWITCH = 1e-280`, the argument is finite and it
   is not an automatic-differentiation variable. Then they call the family's
   `_log_cdf_deep(x, value)` or `_log_sf_deep(x, value)`. The default hook
   returns `safe_log(value)`, which is the old result, so a family without a
   hook is unchanged. The switch lies 28 decades above the smallest normal
   double (about 2.2e-308). Probabilities at or above it are never touched.
   Between 1e-308 and 1e-280 the old route returns a finite value and the new
   one must join it: the rule is that the new route is used only where it is
   at least as accurate as the old one, and where the old value is finite the
   new value is never an exception. The hook call is wrapped in
   `guarded_log_tail`: a routine that raises `ArithmeticError` (including
   `OverflowError` and `ZeroDivisionError`), or returns `nan` or a positive
   number, leaves the old value `log(value)` (which is `-inf` where the
   probability underflowed to zero). The guard reacts only to such failures.
   A wrong but finite negative value is returned as it is, and any other
   exception (`ValueError`, `TypeError`) is not caught, so that a bug in a
   hook is seen and not hidden behind the old value.
   Families that already had accurate overrides (normal, Laplace) are
   untouched.
2. **Formulas** (module `distributions/_log_tails.py` and the family hooks).
   With `H` the cumulative hazard, `log S = -H` and
   `log F = log(-expm1(-H))`, which is `log H` when `H < exp(-700)`; `log H`
   is formed directly so that `H` itself may underflow.
   - Exponential, Weibull, Rayleigh, Pareto, generalized Pareto, geometric:
     the hazard pattern. Lognormal delegates to the normal law's log tails.
   - Gumbel: maximum `log F = -exp(-w)`, minimum `log F = -w - exp(-w)/2`
     (and the mirror for `log S`). Logistic: `-softplus(-z)` and
     `-softplus(z)` without the clamp of `cdf`. Cauchy:
     `-log(pi) - log|x - loc| + log(scale)`, valid where the standardized
     distance exceeds 1e279.
   - Generalized Pareto lower tail: `log|log1p(xi z)| - log|xi|`, which is
     exact when the shape is huge; `log(x - mu) - log(sigma)` when
     `|xi z| < 1e-300` (the first version used the second form always, which
     returned -667.75 for `GeneralizedPareto(0, 1, 1e300).log_cdf(1e-290)`
     where the old route's -687.639 is right).
   - Gamma and chi-square ([EQ-NUM-LOGTAIL-001]): the prefactor
     `x^a e^-x / Gamma(a)` as a logarithm
     (`_special.log_gamma_kernel`) plus the logarithm of the series
     (`gamma_series_sum`, lower tail) or of the modified-Lentz continued
     fraction (`gamma_continued_fraction`, upper tail). These two functions
     were split out of `_gamma_series_p` and `_gamma_continued_fraction_q`,
     which call them, so the existing values are unchanged.
   - Beta, F and Student t ([EQ-NUM-LOGTAIL-002]): the continued fraction of
     the incomplete beta function (`beta_continued_fraction`) with `log x` and
     `log(1-x)` supplied by the caller; for F, `t = log(nu1 x / nu2)`,
     `log y = t - softplus(t)`, `log(1-y) = -softplus(t)`; for Student t,
     `log w = -softplus(log(z^2/nu))` and `log(1-w) = -softplus(-log(z^2/nu))`,
     which stay finite near `|z| = 1e200` where `w` underflows and do not
     cancel when `z^2 << nu`. For large shapes the kernel receives the exact
     offset `x (a+b) - a` (F: `a b (f-1)/(a f + b)`; t:
     `nu (1 - z^2)/(2 (nu + z^2))`, both in rational arithmetic), and for
     `x > 1/2` the fraction forms its first denominator from `1 - x`. Even so
     the fraction at `w` within 1e-6 of one loses digits (3e-14 relative at
     `nu = 1e8`, 1.4e-12 at 1e10, 8e-10 at 1e12; the fraction itself is
     ill-conditioned there), so the Student t hook is used for `nu <= 1e8`
     (relative error at most 3.0e-14 against quadrature in the deep tail,
     6 ulp at the switch) and, above it, only where `t^2 >= 1e-4 nu` (`w` at least 1e-4 from one; at
     most 6e-16 against quadrature at `nu` from 1e8 to 1e15); elsewhere the
     old value is returned, which is `-inf` where `sf` underflows (remaining
     shortfall, below). With the cut-off the result is monotone in `t` up to
     `nu = 1e8`. Above it `log_sf` is not monotone in `t`: at `nu = 1e10`
     it is `-inf` up to `t = 999` (where `t^2 < 1e-4 nu`) and finite from
     `t = 1000` (-499982.83). The first cut-off (`nu = 1e7`) did the same at
     `nu = 1e8`: `StudentT(1e8).log_sf(99.9)` was `-inf` and `log_sf(100.1)`
     was -5015.28 (now -4995.28 and -5015.28).
   - Poisson, binomial, negative binomial ([EQ-DIST-BASE-007]): through the
     classical identities `F_Poisson(k) = Q(k+1, lambda)`,
     `F_Bin(k) = I_(1-p)(n-k, k+1)`, `F_NB(k) = I_p(r, k+1)` and the mirrors
     for `S`, with the routines above. The first version summed the masses
     in log space from `log_pmf` with a 100000-term cap; the review showed
     that it raised where the old route was finite (mean 1e10, `p` below
     4e-4, `r = 1` with a division by zero) and lost 4 to 8 digits at large
     parameters (the absolute error of the `lgamma` differences in
     `log_pmf`, 4e7 ulp at a mean of 1e9). It was replaced, and the sum, the
     cap and `MAX_TAIL_TERMS` are gone. The identities were checked against
     explicit sums at small parameters (relative difference below 1e-60).
     The count-law hooks pass the kernel an exact offset built from the
     float `p` in rational arithmetic (binomial `F`: `(k+1) - p (n+1)`, `S` its
     negation; negative binomial `F`: `p (r+k+1) - r`, `S`:
     `r - p (k+1+r)`), as the F and Student t hooks do. The second version
     passed `p` as `exp(log p)`, which differs from `p` by an ulp and cost 2 to
     4 digits at large `n` or `r` for a `p` that is not a power of two
     (`Binomial(1e11, 0.123).log_cdf(12296283659)`: 11.8 digits, now 14.4).
3. **Cosmetic fix.** `Exponential.isf(1.0)` and `Rayleigh.isf(1.0)` returned
   `-0.0`; they now return `0.0`. This is a demonstrated defect
   (`math.copysign(1.0, Exponential(1.0).isf(1.0))` was -1.0 at the base
   commit and is 1.0; the same for `Rayleigh`); no other value
   changes.
4. **Data and generator.** The offline generator
   (`tools/oracles/generate_distribution_tail_oracles.py`, mpmath, `--output`)
   gained ten families: Rayleigh, Gumbel, logistic, Cauchy, chi-square, F,
   generalized Pareto, Pareto (two regimes each, one of them extreme) and
   geometric and negative binomial (three each), at the same tail levels
   (1e-12, 1e-300, 1e-320, 1e-400, 1e-1000). Roots on the real line are
   searched on `centre + scale sinh(w)`; the quadrature cross-check is not
   run for the Gumbel law (its doubly exponential density overflows the
   tanh-sinh nodes; the closed form is elementary). The allowance of the
   inverse-residual check was corrected from `2e-50` to `1e-49` times the
   sensitivity: a root stored to 50 significant digits has an absolute
   rounding error up to `5e-50 |x|` (half a unit in the last place, which is
   `1e-49 |x|` when the leading digit is one), so the old bound was short by
   a factor of 2.5. The test floor for the stored residual (`residual_log10`)
   changed from 37 to 36 for one record (DT-2905, Pareto `isf` at
   `1 - 1e-12`, root 3e-13 from the support edge, stored to 50 digits). The
   records of the first nine families are unchanged as data; line 1943 of the
   file (the last old record) gained a trailing comma because records follow
   it.
   This revision did not change the data file.
5. **Tests.** `tests/test_log_tail_repair.py` (new) and
   `tests/test_distribution_tail_parity.py` (all 3278 records; the table of
   known shortfalls holds four entries). The revision added
   `LargeParameterTests` and the fallback test: stored mpmath references for
   Poisson means 1e6, 1e9, 1e10, binomial `n` 1e8 and 1e11, negative binomial
   `r = 1, 2` with `p` from 1e-4 to 1e-300, Student t `nu` 1e6 to 1e12, F with
   1e6 and 1e8 degrees of freedom and a GPD shape of 1e300; switch-continuity
   scans (at most 12 ulp for the count laws) for the large-parameter cases; a
   test that a routine that raises or declines leaves the old value; and a
   test that no law raises where the old route was finite. They fail on
   a2864a11 (nine of them fail there) and pass now.

## Consequences

- Rule: the new route is used only where it is at least as accurate as the
  old one, and where the old value is finite the new value is never an
  exception. The rule is enforced by `guarded_log_tail` (any
  `ArithmeticError`, `nan` or positive result gives the old value) and by the
  Student t restriction above. The guard reacts to failures only, not to a
  wrong finite value, so the accuracy statements below rest on the tests and
  the scans, not on the guard.
- `log_cdf` and `log_sf` of the repaired families are finite and accurate in
  the deep tail for the parameter ranges tested (LRE at least 13.0 in the
  stored data; Poisson means 1 to 1e11 at least 14.6 digits, binomial `n`
  1e3 to 1e9 at least 14.97 and the large-parameter references of the tests
  at least 13 digits, against 50-digit references). It is not claimed for
  every parameter: a continued fraction with the argument near one and a huge
  shape (negative binomial with tiny `p` or binomial with `p` near one at
  `n` or `r` in the billions) is accurate to 7 to 12 digits in the deep tail.
  The remaining shortfalls are listed below.
- No exception where the old route returned a value: the first version's
  `ArithmeticError` (100000-term cap) and `ZeroDivisionError` (`r = 1`) are
  gone. A routine that fails returns the old value.
- Cost: the added test is one comparison in the ordinary range. Measured
  (`timeit`, medians of 15 runs of 2000 calls; two runs of the base source
  and one of the new source, microseconds, ordinary range, base to new):
  Exponential `log_cdf` 5.7 to 3.4, Weibull `log_sf` 3.9 to 2.9, Gamma
  `log_cdf` 25.8 to 17.7, Beta `log_sf` 94.1 to 69.8, StudentT(5) `log_cdf`
  139 to 112, Poisson(10) `log_cdf` 27.5 to 29.6, Binomial(50, .3) `log_sf`
  286 to 241. Ratios 0.6 to 1.1 are the machine's run-to-run spread; no
  overhead is measurable. Deep tail, closed forms and the small-parameter
  fractions take 2 to 40 us (Exponential `log_sf(1000)` 2.5, Gamma(3, 1)
  `log_sf(1000)` 10, Poisson(1000) `log_cdf(0)` 11, StudentT(5)
  `log_sf(1e100)` 39). They are not cheap at large parameters: the gamma
  series needs about `sqrt(a)` times a few hundred terms, so
  `Gamma(1e12).log_cdf(1e12 - 37e6)` takes 245 ms and
  `Poisson(1e9).log_sf(1001131784)` 10.5 ms (the upper-tail routines take
  34 us and 37 us). This was left as it is.
- Remaining shortfalls, none a loss against the old route:
  - `Cauchy(0.0, 1e-300).log_pdf(+-3.1830988618379067e+19)` returns `-inf`
    (exact -781.73) because `(x - loc) / scale` overflows; and
    `NegativeBinomial(1000, 0.5).pmf(976)`, `pmf(1023)` have LRE 11.66 and
    11.84 against a minimum of 12 (`KNOWN_SHORTFALLS`). `log_pdf` and `pmf`
    are outside this change.
  - `Student t` with `nu > 1e8` and `t^2 < 1e-4 nu` (for example
    `StudentT(1e10).log_sf(40)`): `-inf` where the exact value is -804.6.
  - Negative binomial with tiny `p` and binomial with `p` near one, deep tail
    (continued fraction with `x` near one and a shape in the billions or
    more; the old values are `-inf` or less accurate, so none is a loss).
    LRE against finite-sum references (50 digits), new and old:
    `NegativeBinomial(56, 1.0442436234066592e-12).log_sf(1182076579836965)`
    -1011.1501521035934 against -1011.15019157478 (7.41 digits; old `-inf`);
    `NegativeBinomial(5, 1e-12).log_sf(735000000000000)` 7.98 digits (old 4.64)
    and `.log_sf(3150000000000000)` 9.89 (old `-inf`);
    `NegativeBinomial(50, 1e-8).log_sf(73500000000)` 8.21 (old 8.21) and
    `.log_sf(315000000000)` 12.16 (old `-inf`);
    `Binomial(1e15, 1 - 1e-12).log_sf(n - 51)` 7.16 (old `-inf`) and
    `.log_sf(n - 4)` 8.51 (old `-inf`). Also `Binomial(1e12, 0.001)
    .log_cdf(998869207)` 12.18 digits, the same as the old value there.
    The earlier statement of 13.8 digits for `r` 1 to 1e6 at `p` from 1e-300
    to 0.999999999999 was wrong for this corner and is withdrawn.
  - Found, not changed: in the ordinary range `NegativeBinomial(56,
    1.0442436234066592e-12)` has `sf` accurate to 2.2 to 3.6 digits and
    `log_sf` to 3.6 to 4.3 digits (at `p k` from 60 to 250); old and new
    values are bit-identical there.
  - `Gamma(1e-300).log_sf(1e-5)` and `log_sf(1e-300)` (the fraction does not
    converge: exact -688.38) and `Beta(1e-300, 1).log_sf(5.3e-4)` (exact
    -688.76; the upper tail is above the split): `-inf` as before.
  - Gamma with an extreme rate (1e-300 or 1e300) and shape 1e4 or more:
    LRE 12.6 (the 1e-16 of `log(rate) + log(x)`, terms of size 700, in code
    that predates this change).
  - `Beta(1e8, 2)` tails: LRE 13.4.
  - Of the 173 records that fall short with the previous source against the
    data file (103 old, 70 new), 169 are repaired.
- Not covered: families without hooks keep the old behaviour, and
  automatic-differentiation arguments (old route).

## Verification evidence

Commands run in the worktree, Python 3.12.1 unless stated; every number comes
from them.

- Bitwise preservation: `tests/test_log_tail_repair.py` compares the new
  methods with a frozen copy of the old route on 40 continuous and 14 discrete
  laws at quantile grids (3938 and 1111 comparisons at probabilities of at
  least 1e-280). A script computing the bits of every such value with the
  source of the base commit `28d40900` (`git archive`) and with the new
  source gave the same SHA-256
  (`5697e49b91850ea2688036602e42367db4f61fd4a481793e8a65bd621f9ac417`) over
  5049 values, before and after the revision; 11 further points lie below the
  switch and were skipped.
- Review reproducers: `NegativeBinomial(1, 1e-300).log_cdf(0)` was
  `ZeroDivisionError`, now -690.7755278982137 (mpmath -690.77552789821371);
  `Poisson(1e10).log_cdf(1e10 - 36.2e5)` was `ArithmeticError`, now
  -659.8076555226528 (mpmath -659.80765552265284);
  `NegativeBinomial(1, 1e-4).log_sf(7000000)` was `ArithmeticError`, now
  -700.0351023385093 (mpmath -700.03510233850871; the old route gave
  -700.0351023384316);
  `Poisson(1e9).log_cdf(998600000)` was -985.1667555540248 (8.3 digits), now
  -985.1667504965195 (mpmath -985.16675049651946);
  `GeneralizedPareto(0, 1, 1e300).log_cdf(1e-290)` was -667.7496769682732,
  now -687.6389103599673 (mpmath -687.63891035996736);
  `Gamma(1e-300, 1).log_sf(1e-5)` was `ArithmeticError`, now `-inf` (the old
  value).
- Switch continuity (new against `log` of the probability at the first
  point below 1e-280): Poisson means 1e6, 1e9, 1e10 and binomial `n` 1e8,
  1e11 at most 3 ulp (they were 2462 to 3.9e7 ulp); negative binomial
  (1e6, .5) 0; Gamma(1e12) at most 11; Student t `nu` 1e6, 1e7 at most 6 (they
  were 62386 at `nu = 1e10`, now the old value there); F(1e6, 1e6) and
  F(1e8, 1e8) differ from the old value by 22 to 264 ulp, but the old value
  is the inaccurate one: against mpmath the new value has relative error at
  most 5e-16 (`F(1e8, 1e8)`: 12.3 digits before).
- mpmath scans at 50 digits (`run_discrete`-style, points located at log
  levels -640 to -1e5 around the switch): Poisson 1 to 1e11 at least 14.6
  digits, binomial `n` 1e3 to 1e9 at least 14.97, negative binomial
  (`r` 1 to 1e6) at least 13.79 at the scan's points, which did not reach the
  corner of tiny `p` (or binomial `p` near one) with a shape in the billions
  (see the remaining shortfalls); Student t `nu` up to 1e8 at least 13.5
  (quadrature references; 2.9e-14 at `nu = 1e8`, `t = 40`) and, above 1e8
  where `t^2 >= 1e-4 nu`, at least 14.7.
- B6 check (large parameters, `p` not a power of two), 12 to 16 digit
  references from direct pmf sums at 60 digits: `Binomial(1e11, 0.123)`
  `log_cdf(12296283659)` 14.36 digits (second version 11.8, as the review
  measured; old 14.24); `Binomial(1e12, 0.999).log_cdf(998998868781)` 15.67
  (second version 12.4; old 15.75);
  `Binomial(1e12, 0.3).log_cdf(299983602061)` 13.74;
  `NegativeBinomial(1e9, 0.123)` `log_cdf(7121469132)` 15.10 and
  `log_sf(7138699977)` 15.51 (second version 12.37 for the `log_cdf`; old
  16 or more and 15.45);
  `NegativeBinomial(1e8, 0.3).log_sf(234332494)` 15.59. The first-point-
  below-the-switch join stays within 12 ulp for these laws too.
- Tests: the two new or modified files 37 passed on 3.12 (28 and 9) and
  `unittest` on Python 3.11.15 ran 37 OK; in a `python:3.12-slim` container
  the two files plus `test_distributions`, `test_discrete_distributions` and
  `test_distribution_extensions` ran 78 OK. All 28 test files named below
  (distribution, catalog, discrete, differentiable, hot path, numerical
  regression, rare event, forecast and measurement files that call
  `log_cdf`/`log_sf` or the special functions, plus the contract,
  architecture, stability and API reference tests): 535 passed, 3 skipped
  (slow tier), 7994 subtests. `tools/generate_api_reference.py` changes
  nothing (no public name).
- `ruff check` on the changed source, tests and generator: all checks passed;
  `mypy --strict` on the 21 changed or new source files: no issues.
- Data: the fixture is the one of the first version (3278 records, 844,433
  bytes; two generator runs and the committed file have the same SHA-256,
  starting d3fdf582); the first 1943 record lines are identical to the base
  file (line 1943 only gained a trailing comma) and all 1943 old records are
  equal as data. Previous source against it: 173 records below their
  minimum (103 + 70); new source: 4 (two Cauchy `log_pdf`, two negative
  binomial `pmf`).
