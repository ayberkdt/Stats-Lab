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
   double (about 2.2e-308) so that the probabilities of the old route that
   keep full digits (all above 1e-280) are never touched; below it, in the
   normal range down to 1e-308, both routes are accurate and agree (tested).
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
     `log w = log nu - 2 log|z| - log1p(nu/z^2)` and
     `log(1-w) = -log1p(nu/z^2)`, which stay finite near `|z| = 1e200`
     where `w` underflows.
   - Poisson, binomial, negative binomial ([EQ-DIST-BASE-007]): the log of the
     tail as `log t_0 + log(sum of ratios)`, summed from the boundary mass,
     with a geometric remainder bound `t b / (1 - b) <= 1e-17 total` and a cap
     `MAX_TAIL_TERMS = 100000`. If the cap is reached `ArithmeticError` is
     raised: a result is either accurate or an error, never a truncated sum.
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
   rounding error up to `5e-50 |x|`, which the old bound understated by a
   factor of two when the leading digit is one. The records of the first nine
   families are unchanged.
5. **Tests.** `tests/test_log_tail_repair.py` (new) and
   `tests/test_distribution_tail_parity.py` (all 3278 records; the table of
   known shortfalls now holds four entries, below).

## Consequences

- `log_cdf` and `log_sf` of the repaired families are finite and accurate
  (LRE at least 13.0 in the stored data) wherever the logarithm is a double.
  Where it is not (a Weibull `-H` beyond 1.8e308), the result is `-inf`.
- Behaviour change: a discrete tail whose sum cannot be settled within 100000
  terms raises `ArithmeticError` where the old route returned `-inf`:
  `Poisson(1e12).log_cdf(999960000000)` was `-inf` and now raises, while
  `Poisson(1e9).log_cdf(998600000)` was `-inf` and is now -985.1668. A
  `-inf` is never replaced by a wrong finite number.
- Cost: the added test is one comparison in the ordinary range (see the
  timings); the deep route costs a few microseconds for closed forms and 12 to 20
  for the fractions and sums (last item below).
- Remaining shortfalls (listed in `KNOWN_SHORTFALLS`, none of them a
  `log_cdf` or `log_sf` value):
  `Cauchy(0.0, 1e-300).log_pdf(+-3.1830988618379067e+19)` returns `-inf`
  (exact -781.73) because `(x - loc) / scale` overflows;
  `NegativeBinomial(1000, 0.5).pmf(976)` and `pmf(1023)` have LRE 11.66 and
  11.84 against a minimum of 12 (log-gamma terms of size 7e3 cancel). They are
  not repaired here: `log_pdf` and `pmf` are outside this change.
- Of the 173 records that fall short with the previous source against the new
  file (103 old, 70 of the new families), 169 are repaired; the four above
  remain.
- Not covered: families without hooks keep the old behaviour (the other
  families of the inventory were not examined), argument values that are automatic-differentiation variables
  (they keep the old route), and probabilities between 1e-308 and 1e-280,
  where the old route is already accurate.

## Verification evidence

Commands run in the worktree, Python 3.12.1 unless stated; every number comes
from them.

- Bitwise preservation: `tests/test_log_tail_repair.py` compares the new
  methods with a frozen copy of the old route on 40 continuous and 14 discrete
  laws at quantile grids (3938 and 1111 comparisons at probabilities of at
  least 1e-280). Independently, a script computing the bits of every such
  value with the source of the base commit `28d40900` (extracted with
  `git archive`) and with the new source gave the same SHA-256
  (`5697e49b91850ea2688036602e42367db4f61fd4a481793e8a65bd621f9ac417`) over
  5049 values; 11 further points lie below the switch and were skipped.
- `python -m pytest tests/test_log_tail_repair.py tests/test_distribution_tail_parity.py`:
  28 passed (19 and 9). On Python 3.11.15 (`unittest`): 28 tests OK. In a
  `python:3.12-slim` container (Linux, those two files plus
  `test_distributions`, `test_discrete_distributions` and
  `test_distribution_extensions`): 69 tests OK.
- Previous source on the new data file: 173 of 3278 records below their
  declared minimums (103 among the old 1943, 70 among the new); new source:
  4 (two Cauchy `log_pdf` and two negative binomial `pmf` records, the four
  entries of `KNOWN_SHORTFALLS`), 0 among the old 1943.
- Fixture: 3278 records, 844,433 bytes; the first 1943 record lines are
  byte-identical to the file of the base commit. The generator was run twice
  with `--output`; the two outputs and the committed file have the same
  SHA-256 (starting d3fdf582); three ppf/isf tie candidates were dropped (geometric 0.5,
  negative binomial (5, 0.5) and (1000, 0.5), at p = 0.5).
- Related tests (distribution, catalog, discrete, hot path, numerical
  regression, rare event, forecast and measurement files that call
  `log_cdf`/`log_sf` or the special functions): 472 passed, 3 skipped (slow
  tier), 7908 subtests. Documentation contract, architecture and stability:
  14 passed. `tests/test_api_reference.py`: 2 passed after
  `tools/generate_api_reference.py` (no public name changed, no diff).
- `ruff check` on the changed source, tests and generator: all checks passed;
  `mypy --strict` on the 21 changed or new source files: no issues.
- Timing (`timeit`, 2000 calls, median of 15 runs, two runs per source tree,
  medians of the two in microseconds, before to after): ordinary range
  `Exponential log_cdf` 5.68 to 4.38, `Weibull` 5.80 to 5.89, `Gamma log_cdf`
  25.8 to 28.5, `Gamma log_sf` 51.4 to 46.1, `Beta log_sf` 94.1 to 84.6,
  `StudentT(5) log_cdf` 139 to 117, `Poisson(10) log_sf` 55.2 to 63.2,
  `Binomial(50, 0.3) log_sf` 286 to 253. Ratios range from 0.77 to 1.27 in
  both directions, which is the run-to-run spread; no overhead is
  measurable. Deep tail (the old value was `-inf` or wrong): `Exponential
  log_sf(1000)` 2.29 to 2.28, `Gamma(3, 1).log_sf(1000)` 9.06 to 13.0,
  `StudentT(5).log_sf(1e100)` 13.9 to 17.1, `Poisson(1000).log_cdf(0)` 9.45
  to 12.0.
