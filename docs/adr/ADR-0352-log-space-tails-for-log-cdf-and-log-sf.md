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
   computed is below `LOG_TAIL_SWITCH = 1e-314`, the argument is finite and it
   is not an automatic-differentiation variable. Then they call the family's
   `_log_cdf_deep(x, value)` or `_log_sf_deep(x, value)`. The default hook
   returns `safe_log(value)`, which is the old result, so a family without a
   hook is unchanged. The rule that holds, and the only one claimed: **at or
   above 1e-314 the old value is returned bit for bit; below it the log-space
   route is used, except where the hook or the guard falls back to the old
   value (below).** The switch is a subnormal number (the smallest normal
   double is 2.2250738585072014e-308); it was first 1e-280, then the smallest
   normal double, and both choices were rejected by measurement:
   - At 1e-280 the new route replaced old values that were accurate. A review
     found the incomplete beta function with a huge first shape and its
     argument within about 1e-5 of one (binomial, negative binomial) up to
     4500 ulp from the exact value where the old route was 2 to 15 ulp, and
     Student t with `nu` from 1e7 to 1e8 up to 359 ulp against 1.6.
   - At the smallest normal double the same corners are still worse in the
     subnormal numbers just below it, where `log` of the old probability has
     an absolute error of at most `2.5e-324/p` (2.5e-15 at 1e-309, 2.5e-12 at
     1e-312, 2.5e-10 at 1e-314). Measured against 50-digit references (140
     random count-law points with non-dyadic `p`, `n` up to 1e12 and `r` up to
     1e9 at log levels from -709 to -743; Student t `nu` from 1e5 to 1e8 at
     probabilities from 2e-308 to 1e-323): at log levels -709 to -716 (1e-309
     to 1e-311) the new route was worse than the old value at 26 of 54 count
     points (by up to 3.3 digits: `Binomial(1.13e11, 6.6e-6).log_cdf` 12.28
     against 15.56), at -719 to -721 (6e-313 to 8e-314) at 12 of 140 (up to
     2.8 digits: `Binomial(3.95e11, 0.999999).log_sf` 11.72 against 14.51),
     at -722 (3e-314) and below 0 of 86 (25 at -722, then 61 at -730, -738 and
     -743). Student t with `nu >= 1e7` was worse than the old value at 1e-312
     and above and at 2e-313 for `nu` 5e7 and 1e8 (new up to 190 ulp from the
     quadrature value against 0.3 to 20 for the old one) and better from
     1e-315 down (all 20 points with `nu >= 1e7`). The old value loses a
     digit per decade below the smallest normal double, so the switch is
     1e-314: above it the old value is returned and nothing can be worse.
     Below it the new route was at least as accurate at every point of this
     first sample. An independent check of 232 binomial points below 1e-314
     found 13 where it was worse, by up to 1.9 digits, all with `n` from 1e10
     to 1e12 and `p` within about 1e-5 of 0 or 1, at probabilities from about
     7e-315 to 1.2e-315 (none of the 148 points below that):
     `Binomial(395000000000, 0.999999).log_sf(394999628591)` returns
     -723.5106220469173 (11.20 digits) where the old value is
     -723.5106220424377 (13.13 digits; reference -723.51062204238348), and
     `Binomial(146917235575, 0.9999998012820088).log_sf(146917212621)` gives
     11.28 against 12.94. The continued fraction in that corner has a nearly
     constant absolute error of 4e-9 to 8e-9 while the old value's error grows
     like 2.5e-324/p, so the crossover for these laws is near 1e-316 and moves
     deeper as the parameters grow. No switch makes the rule a guarantee;
     moving it deeper would cost Student t (at 3e-315 the old value is 14,304
     ulp off, the new route 10 ulp).
   The hook call is wrapped in
   `guarded_log_tail`: a routine that raises `ArithmeticError` (including
   `OverflowError` and `ZeroDivisionError`), or returns `nan` or a positive
   number, leaves the old value `log(value)` (which is `-inf` where the
   probability underflowed to zero). The guard reacts only to such failures.
   A wrong but finite negative value is returned as it is, and any other
   exception (`ValueError`, `TypeError`) is not caught, so that a bug in a
   hook is seen and not hidden behind the old value.
   Families that already had accurate overrides (normal, Laplace) are
   untouched. What is given up: between 1e-314 and 1e-280 the repair is not
   applied, and where the old value is poor it stays poor (it was repaired in
   the second version): `NegativeBinomial(2, 1e-5).log_sf(66149270)` has 11.34
   digits, `NegativeBinomial(1e8, 0.3).log_sf(234332494)` 12.91,
   `NegativeBinomial(2, 1e-4).log_sf(6614628)` 12.95,
   `NegativeBinomial(1, 1e-4).log_sf(6549672)` 12.96,
   `Binomial(1e12, 0.3).log_cdf(299983602061)` 14.05 and
   `Binomial(1e11, 0.123).log_cdf(12296283659)` 14.24 (each from the old
   route, against 50-digit sums; the repaired route had 13.7 to 15.9 there).
2. **Formulas** (module `stats/distributions/_log_tails.py` and the family hooks).
   With `H` the cumulative hazard, `log S = -H` and
   `log F = log(-expm1(-H))`, which is `log H` when `H < exp(-700)`; `log H`
   is formed directly so that `H` itself may underflow.
   - Exponential, Weibull, Rayleigh, Pareto, generalized Pareto, geometric:
     the hazard pattern. Lognormal delegates to the normal law's log tails.
   - Gumbel: maximum `log F = -exp(-w)`, minimum `log F = -w - exp(-w)/2`
     (and the mirror for `log S`). Logistic: `-softplus(-z)` and
     `-softplus(z)` without the clamp of `cdf`. Cauchy:
     `-log(pi) - log|x - loc| + log(scale)`, valid where the standardized
     distance exceeds 3e313 (the probability is below 1e-314).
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
     (relative error at most 3.3e-14 against quadrature at probabilities of
     1e-315 and below, `nu = 1e8`; at the switch the jump from the old value is
     the rounding of the subnormal, `2.5e-324/p`, up to 4400 ulp at 1e-314) and,
     above it, only where `t^2 >= 1e-4 nu` (`w` at least 1e-4 from one; at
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
     (`Binomial(1e11, 0.123).log_cdf(12296283659)`: 11.8 digits with `exp(log p)`,
     14.36 with the exact offset; at that point, a probability of 1e-280, the
     old value is now returned, 14.24 digits). At log level -725 (1e-315) the
     same law has 14.13 digits with the exact offset.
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
   `tests/test_distribution_tail_parity.py` (all 3278 records, thresholds
   unchanged; the table of known shortfalls holds four entries). The
   bitwise test covers every probability at or above the switch on grids that
   include the levels 1e-300, 1e-305, 2.3e-308, 1e-310 and 1e-311;
   `NormalBandTests` pins the review reproducers (binomial with a huge `n` and
   `p` near 1e-6 or one, Student t `nu` 1e7 to 1e8 at 1e-290 to 1e-307) as bit
   for bit equal to the old route, and the subnormal band above the switch for
   Student t (`nu = 1e8`, `t` 37.55 to 37.8). `LargeParameterTests` holds
   50-digit references at log level -725 (1e-315) for Poisson means 1e6, 1e9,
   1e10, binomial `n` 1e8, 1e11 and 1e12 (also `p` = 0.123, 0.3, 0.999),
   negative binomial `r` = 1, 2, 1e8, 1e9 (`p` = 1e-5, 1e-4, 0.123, 0.3) and at
   -1500, F with 1e6 and 1e8 degrees of freedom, Student t `nu` 1e6 to 1e12
   (`log level` -804 and below), a GPD shape of 1e308, and the fallback test.
   Switch-continuity scans run from probability 1e-300 to 1e-320: above the
   switch the old bits, below it agreement with `log` of the probability
   within 8 ulp plus `2.5e-324/p` of the rounding of the subnormal.
   The two files hold 40 tests (31 and 9). The count laws join the old value
   within 20 ulp plus that rounding.

## Consequences

- Rule (exactly what holds): at or above 1e-314 `log_cdf` and `log_sf` return
  the old value bit for bit; below it the log-space route is used, except
  where the hook falls back to the old value (Student t with `nu > 1e8` and
  `t^2 < 1e-4 nu`, the gamma and beta routines that decline or do not
  converge, tiny gamma and beta shapes) or `guarded_log_tail` does (any
  `ArithmeticError`, `nan` or positive result). Where the old value is finite
  the new route never raises. The guard reacts to failures only, not to a
  wrong finite value, so the accuracy statements below rest on the tests and
  the scans, not on the guard. "At least as accurate as the old value" is a
  measurement below 1e-314 (61 of 61 count-law points and 20 of 20 Student t
  points, see the switch rule), not a guarantee for every parameter.
- `log_cdf` and `log_sf` of the repaired families are finite and accurate
  below 1e-314 for the parameter ranges tested (LRE at least 13.0 in the
  stored data; the log-level -725 references of the tests at least 13.88
  digits for the count laws, at least 15 for F and 13.5 for Student t; Poisson means 1 to
  1e11 at least 14.6 digits, binomial `n` 1e3 to 1e9 at least 14.97 in the
  earlier scans). It is not claimed for every parameter: a continued fraction
  with the argument near one and a huge shape (negative binomial with tiny `p`
  or binomial with `p` near one at `n` or `r` in the billions) is accurate to
  7 to 12 digits in the deep tail. The remaining shortfalls are listed below.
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
    LRE against finite-sum references (50 digits), the value returned now
    and the old value:
    `NegativeBinomial(56, 1.0442436234066592e-12).log_sf(1182076579836965)`
    -1011.1501521035934 against -1011.15019157478 (7.41 digits; old `-inf`);
    `NegativeBinomial(5, 1e-12).log_sf(3150000000000000)` 9.89 (old `-inf`);
    `NegativeBinomial(50, 1e-8).log_sf(315000000000)` 12.16 (old `-inf`);
    `Binomial(1e15, 1 - 1e-12).log_sf(n - 51)` 7.16 (old `-inf`) and
    `.log_sf(n - 4)` 8.51 (old `-inf`). Two points of the same kind lie above
    1e-314 and return the old value: `NegativeBinomial(5, 1e-12)
    .log_sf(735000000000000)` (4.64 digits; the log-space route has 7.98) and
    `NegativeBinomial(50, 1e-8).log_sf(73500000000)` (8.21, the same).
    The earlier statement of 13.8 digits for `r` 1 to 1e6 at `p` from 1e-300
    to 0.999999999999 was wrong for this corner and is withdrawn.
  - Just below 1e-314 (about 7e-315 to 1.2e-315) the new route is less
    accurate than the old value at 13 of 232 binomial points in the near-one
    corner (`n` 1e10 to 1e12), by up to 1.9 digits (listed under the switch
    rule above).
  - Between 1e-314 and 1e-280 the old value is returned even where it is
    less accurate than the log-space route would be; the digits of those old
    values are listed under the switch rule above (worst 11.34, at
    `NegativeBinomial(2, 1e-5).log_sf(66149270)`).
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
  laws at quantile grids that include the levels 1e-300, 1e-305, 2.3e-308,
  1e-310 and 1e-311, at every probability at or above 1e-314. A script
  computing the bits of every such value with the source of the base commit
  `28d40900` (`git archive`) and with the new source gave the same SHA-256 in
  three runs: the old grid at probabilities of at least 1e-280, 5049 values,
  `5697e49b91850ea2688036602e42367db4f61fd4a481793e8a65bd621f9ac417` (the
  digest of the earlier versions, unchanged); the extended grid at
  probabilities of at least the smallest normal double (2.2250738585072014e-308),
  5516 values (406 skipped), `6cd08163afd496c3fffd728e8f96610958b0b7809c97b61c6522d6615845167f`;
  the extended grid at probabilities of at least 1e-314, 5877 values (45
  skipped), `5df8d418cdfa9fcdb86d50afffc318f566b847aace0b26aaae73387436fae99d`.
- Review reproducers of the 1e-280 switch, now bit for bit the old value
  (`NormalBandTests`): binomial with a huge `n` and `p` or `1 - p` near 1e-6
  (the review's `Binomial(51044269361, 1.4458e-06).log_cdf(63765)` has a
  probability of 2.2e-313, above 1e-314, and returns the old value) and
  Student t
  `nu` 1e7 to 1e8 at probabilities of 1e-290, 1e-300 and 1e-307 (for
  `nu = 5e7`, `t = 37.0473507194`, new 359 ulp from the quadrature value
  before, 0.6 now).
- Earlier reproducers, values now: `NegativeBinomial(1, 1e-300).log_cdf(0)`
  -690.7755278982137 (mpmath the same; the log-space route of the first version
  raised `ZeroDivisionError`, the old route is exact), `Poisson(1e10)
  .log_cdf(1e10 - 36.2e5)` -659.8076555226528 (mpmath the same),
  `NegativeBinomial(1, 1e-4).log_sf(7000000)` -700.0351023384316 (mpmath
  -700.03510233850871, 1.1e-13), `Poisson(1e9).log_cdf(998600000)`
  -985.1667504965195 (below 1e-314, the log-space route; was -985.1667555540248,
  8.3 digits), `GeneralizedPareto(0, 1, 1e300).log_cdf(1e-290)`
  -687.6389103599673 (mpmath the same; the old route is right there),
  `Gamma(1e-300, 1).log_sf(1e-5)` `-inf` (the old value).
- Switch continuity (the log-space route against `log` of the probability at
  the first point below 1e-314, whose rounding is up to `2.5e-324/p`,
  5e-10 at that point): count laws within 20 ulp plus that rounding
  (`Poisson` 1e6, 1e9, 1e10, binomial `n` 1e8, 1e11 and 1e12 with `p` 0.5,
  0.123, 0.999, negative binomial `r` 1e6, 1e9); the 33 continuous cases
  within 8 ulp plus that rounding from 1e-300 to 1e-320, monotone along `x`;
  Student t `nu` 1e6 and 1e7 within 200 ulp plus the rounding (measured jump
  at `nu` 1e6, 1e7, 1e8: 223, 2739, -926 ulp, against a rounding of 4400).
- Subnormal band, new route against the old value (50-digit references;
  the method is in `e12_notes.md`): 140 count-law points
  (`Binomial` `n` 1e6 to 1e12 and `NegativeBinomial` `r` 10 to 1e9, `p` from
  1e-6 to 1 - 1e-6, not powers of two) at log levels -709, -712, -716, -722,
  -730, -738, -743 and 140 more at -719, -720, -721: the new route was worse
  than the old value at 26 of 54 points at -709 to -716 (worst 3.3 digits), 12
  of 140 at -719 to -721 (worst 2.8 digits), and at 0 of 86 at -722 to -743;
  Student t `nu` 1e5 to 1e8 at probabilities of 2e-308 to 1e-323: the new
  route was better at 20 of 20 points with `nu >= 1e7` from 1e-315 down, worse
  at about half of the points from 2e-308 to 2e-313 (the old value has
  0.1 to 20 ulp there, the new 5 to 215). This is the basis of the switch at
  1e-314. Other continued-fraction families (Gamma, chi-square, Beta, F,
  Student t `nu` below 1e6, Poisson) at probabilities from 2e-308 to 1e-318:
  the new route lost at most 1.6 digits (`StudentT(30)` at 1e-309: 15.81
  against 17.42; `Gamma(1000, 8)`: 15.12 against 16.33) down to 1e-311 and
  was better, by 1.4 to 8 digits, from 1e-312 on.
- mpmath scans at 50 digits (`run_discrete`-style, points located at log
  levels -640 to -1e5 around the old switch): Poisson 1 to 1e11 at least 14.6
  digits, binomial `n` 1e3 to 1e9 at least 14.97, negative binomial
  (`r` 1 to 1e6) at least 13.79 at the scan's points, which did not reach the
  corner of tiny `p` (or binomial `p` near one) with a shape in the billions
  (see the remaining shortfalls); Student t `nu` up to 1e8 at least 13.5
  (quadrature references; 2.9e-14 at `nu = 1e8`, `t = 40`) and, above 1e8
  where `t^2 >= 1e-4 nu`, at least 14.7. Those scans were run with the
  switch at 1e-280; below 1e-314 they apply to the present code.
- B6 check (large parameters, `p` not a power of two), at log level -725
  (1e-315), from direct pmf sums at 60 digits: `Binomial(1e11, 0.123)`
  `log_cdf` 14.13 and `log_sf` 14.52; `Binomial(1e12, 0.999)` 15.99 and
  13.88; `Binomial(1e12, 0.3)` 14.88 and 14.44; `NegativeBinomial(1e9, 0.123)`
  15.42 and 16.77; `NegativeBinomial(1e8, 0.3)` 15.64 and 16.20; all within
  1e-13 relative in the tests.
- Old values in the normal band (returned now, 50-digit sums), as measured
  once against stored references: `NegativeBinomial(2, 1e-5).log_sf(66149270)`
  11.34 digits; `NegativeBinomial(1e8, 0.3).log_sf(234332494)` 12.91
  (697 ulp; the second version had 15.59); `NegativeBinomial(2, 1e-4)
  .log_sf(6614628)` 12.95; `NegativeBinomial(1, 1e-4).log_sf(6549672)`
  12.96; `Binomial(1e12, 0.3).log_cdf(299983602061)` 14.05 (51 ulp; 13.74
  with the second version); `Binomial(1e11, 0.123).log_cdf(12296283659)`
  14.24; `Binomial(1e12, 0.999).log_cdf(998998868781)` and
  `NegativeBinomial(1e9, 0.123).log_sf(7138699977)` 15.67 and 15.51 (the
  second version returned the same bits, not different values).
- Tests (round 4): `tests/test_log_tail_repair.py` and
  `tests/test_distribution_tail_parity.py`, 40 tests (31 and 9), pass on
  Python 3.12 and, with `unittest` under `uv run --python 3.11`, on 3.11. Twenty-nine
  test files (those two, distribution, catalog, discrete, differentiable, hot
  path, numerical regression, rare event, forecast, contract, architecture,
  stability, batch and lab contract, documentation contract, API reference
  and benchmark catalog tests) ran with `pytest` on 3.12 with no failure and
  one skip (slow tier). The parity records change no status against the
  previous commit (3274 pass, the same 4 known shortfalls) and none loses
  more than 0.3 digits; 169 of the 173 records the base source misses are
  repaired. No Linux container run in this round.
- `ruff check` on the changed source, tests and generator: all checks passed;
  `mypy --strict` on the 21 changed or new source files: no issues.
- Data: the fixture is the one of the first version (3278 records, 844,433
  bytes; two generator runs and the committed file have the same SHA-256,
  starting d3fdf582); the first 1943 record lines are identical to the base
  file (line 1943 only gained a trailing comma) and all 1943 old records are
  equal as data. Previous source against it: 173 records below their
  minimum (103 + 70); new source: 4 (two Cauchy `log_pdf`, two negative
  binomial `pmf`).
