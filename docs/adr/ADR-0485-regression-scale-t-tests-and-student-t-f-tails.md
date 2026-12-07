# ADR-0485: Regression scale and offset, t tests, and the tails of the Student t and F sampling distributions

- Status: Accepted
- Date: 2026-12-07

## Context

Probes of the regression fits, the t tests and the sampling-distribution
tails with responses of very large or very small magnitude, with a large
common offset in the data, with confidence levels next to one and with
arguments far in the tail found the defects below. Each was reproduced on
the code before this record against an exact closed form or against `mpmath`
arithmetic of 50 to 120 digits, and each has a test that fails on the
previous code. Severity: P1 is a wrong value returned without a flag, P2 a
loss of accuracy or a failure that is reported, P3 a minor matter.

1. **`fit_linear_model`, `fit_simple_linear_regression` and `fit_glm` at an
   extreme response scale (P1 below, P2 above).** The response of a 20-point
   fit was multiplied by a scale `s` and the fit compared with the fit at
   `s = 1`. For `s <= 1e-170` the sum of squares underflows:
   `fit_linear_model` returned standard errors of `0` and a `R^2` of `nan`,
   `fit_simple_linear_regression` a residual sum of squares of `0.0` and a
   `R^2` of `1.0`, and `fit_glm` standard errors of `0` with `converged`
   true. At `s = 1e-160` the coefficients and standard errors of
   `fit_linear_model` were off by up to `2.0e-2` in relative terms. For
   `s >= 1e160` all three raised `OverflowError` with the message
   `(34, 'Result too large')`, which names nothing of the cause (P2). The
   three functions were correct for `s` from `1e-150` to `1e150`.
2. **The same fits with a large offset in the response (P2).** For
   `y = 1e12 + 2 x + e` with `e` of standard deviation `0.1` (30 points,
   seeded), the sums of squares were formed from `y` and not from its
   deviations from the offset. The relative error of the coefficient
   standard errors was `9.0e-5` (`fit_linear_model`), of the residual sum of
   squares `1.8e-4` (`fit_linear_model`) and `9.1e-5`
   (`fit_simple_linear_regression`), of `R^2` `7.8e-8` and of the slope
   `2.7e-6`.
3. **`fit_glm` failure message (P3).** A step-halving failure that comes
   from a numerically rank deficient or very ill conditioned weighted design
   said only that step halving failed, which sends the reader to the step
   and not to the design.
4. **`one_sample_t_test` with a large offset (P1).** The numerator was
   formed as `mean(x) - mu0` with the mean rounded first. With 20 values
   from a seeded generator, the null `0.1` above the offset and offsets
   `1e8`, `1e12` and `1e15`, the statistic had relative errors `1.0e-7`,
   `1.41e-3` and `4.0`. At the offset `1e15` the statistic was
   `0.6367598303280598` for `0.127351966065612`, and the two-sided p value
   `0.5318789211` for `0.9000000131`. `paired_t_test` and
   `two_sample_t_test` were already within `3e-16` of exact for offsets up
   to `1e12` and within `1.3e-15` at `1e15`.
5. **The t tests at an extreme data scale (P2).** The same samples
   multiplied by a scale `s`: `one_sample_t_test` raised `ValueError`
   ("values has zero variance") for `s` of `1e-300` and `1e-170`, although
   the values are not constant, and `OverflowError` ("integer division
   result too large for a float") for `s >= 1e155`. `two_sample_t_test`
   raised `ZeroDivisionError` at `1e-160` and `1e-150` and `OverflowError`
   at `1e150` and above. At `s = 1` the statistics are `0.772819088741` (one
   sample) and `0.749714254928` (two samples).
6. **Confidence levels near one (P2).** `normal_mean_confidence_interval`,
   `wilson_score_interval` and the t-test intervals took the critical value
   from the probability `0.5 + 0.5 c`, which rounds `1 - c` away when `c` is
   near one. For `wilson_score_interval(3, 10)` the relative error of the
   lower bound against the closed form (quantile at 100 digits) was
   `7.4e-12` at `c = 1 - 1e-6` and `3.91e-6` at `c = 1 - 1e-12`; at
   `c = 0.5` and `0.95` it was `1.0e-16` and `2.3e-16`.
7. **`student_t_sf`, `student_t_two_sided_p` and `f_sf` far in the tail (P1)
   and at small arguments (P2).** For the Cauchy case the two-sided tail
   `(2/pi) atan(1/t)` was `0.0` at `t = 1e155`, `1e200` and `1e300` (the
   values are `6.4e-156`, `6.4e-201` and `6.4e-301`), because `t^2`
   overflows. For `nu = 2` the tail was `0.0` at `t = 1e155` and `1e160`;
   for `nu = 0.5` at `t = 1e200` it was `0.0` for `6.41e-101`;
   `f_sf(1e307, 100, 0.5)` was `0.0` for `1.38e-77`. For small `t` the
   complement of the two-sided p value, formed as `1 - I_x(nu/2, 1/2)` with
   `x = nu/(nu + t^2)` rounded, lost the argument: `1 - p` at `(t, nu)` of
   `(1e-4, 1e8)` had relative error `5.4e-2`, at `(1e-6, 40)` `1.8e-3`, and
   at `(1e-8, 3)` it was `0` for `7.35e-9`. At `t = 1e-8` the Cauchy tail
   had relative error `6.4e-9`. `student_t_two_sided_p(0.01, 40)` had
   relative error `1.78e-13`.
8. **`beta_binomial_pmf` at large counts or shapes (P1).** The log mass was
   formed from `lgamma` values and their differences. On 600 seeded cases
   (counts up to `1e15`, shapes from `1e-300` to `1e6`) 590 were evaluated
   and 10 raised `ValueError` ("math domain error"). Of the 590, 204 had an
   absolute error in the log mass above `max(1e-10, 1e-12 |value|)`, the
   largest being `1.9`. With the counts small against the shapes the error
   grew with the shapes: for `x = 10`, `n = 16` the relative error of the
   mass was `4.4e-11` at shapes `(8e5, 7e4)`, `5.2e-6` at `(8e11, 7e10)` and
   `1.86e-3` at `(8e14, 7e13)`. For `x = 5`, `n = 10` and both shapes
   `1e300` (the exact value is `0.24609375`) the function returned `1.0`.

## Decision

1. **Response rescale in the three fits.** A response whose largest
   magnitude lies outside `1e-100` to `1e100` is multiplied by `2^-e`, with
   `e` from `frexp` of that magnitude, before the fit. A power of two is
   exact, so the fit is the fit of the original response times a known
   factor and ordinary responses are not touched. Coefficients, residuals,
   standard errors, variances and sums of squares are multiplied back by the
   matching power of `2` (the squares by `2^(2e)`). A quantity that cannot
   be represented after that (it overflows or is not a normal double) raises
   `ValueError` whose message says that the quantity is not representable in
   double precision at this response scale and asks for a rescaled response.
   The fit is refused as a whole; a partial result is not returned. This is
   partial: the range in which the three fits are correct is `1e-150` to
   `1e150` for the data of item 1, and outside it they refuse (see
   Consequences).
2. **Offset shift.** When the design has a constant column, the response
   keeps one sign and its range is at most `1e-6` of `|c|`, with `c` its
   mean, the response is fitted after subtracting `c`, and `c` is added back
   to the constant coefficient. Every difference `y - c` is exact where `y`
   and `c` are within a factor of two (Sterbenz) and is otherwise rounded
   once, so the sums of squares are taken from the deviations, not from `y`.
   `fit_simple_linear_regression` does the same. `fit_glm` does not shift;
   it only rescales.
3. **`fit_glm` message.** When the step-halving failure occurs and the
   smallest `|R_jj| / ||x_j||` of the weighted design is below `1e-6`, the
   message adds that the weighted design is numerically rank deficient or
   very ill conditioned. The condition for the failure is not changed.
4. **t-test numerator and scale.** The one-sample numerator `mean(x) - mu0`
   is the exactly rounded sum of the `n` values and `n` copies of `-mu0`,
   divided by `n`, so the null enters before the sum is rounded. Data (and
   the null) are multiplied by a power of two when their spread is outside
   the safe range, the statistic, the standard error and the interval are
   formed on the rescaled values, and the estimate, the standard error and
   the bounds are scaled back. A result that cannot be represented raises
   `ValueError`. `tost_equivalence_test` calls the one-sided t tests at the
   equivalence bounds, so it takes the same numerator.
5. **Critical values from the tail probability.** The normal critical value
   is `isf((1 - c)/2)` of the standard normal, and the t critical value is
   `-t_critical((1 - c)/2, df)`. For `c >= 0.5` the difference `1 - c` is
   exact, so the tail probability is not rounded.
   `normal_mean_confidence_interval`, `wilson_score_interval`,
   `student_t_mean_confidence_interval` and the intervals inside the t tests
   use it.
6. **Tails of the t and F laws.** With `x = nu/(nu + t^2)` the two-sided p
   value of `student_t_two_sided_p` is `I_x(nu/2, 1/2)` and its complement
   is `I_(1-x)(1/2, nu/2)`. Both are taken from
   `regularized_beta_pair(nu/(nu + t^2), t^2/(nu + t^2), nu/2, 1/2)` of
   ADR-0482, with `1 - x` formed as `t^2/(nu + t^2)` and not by subtraction.
   When `t^2` overflows, `x = (sqrt(nu)/|t|)^2` is formed from the ratio,
   and for `x < 2^-60` the tail is the first term of the series,
   `x^a / (a B(a, b))`, evaluated through `log x` as
   `exp(a log x - log B(a, b) - log a)`, which is zero only below the range
   of the double (`exponent <= -745.2`). `student_t_sf` and `f_sf` use the
   same two steps.
7. **Beta-binomial log mass.** With `N = n + a + b`, `p = (x + a)/N` and
   `h(u) = log1p(u) - u`, every factorial and gamma value is written through
   Stirling's formula, the terms `-z` cancel and the terms `z log z` combine
   into four deviation terms, `x h(-D/(N x))`, `(n - x) h(D/(N (n - x)))`,
   `a h(D/(N a))` and `b h(-D/(N b))`, with `D = x b - (n - x) a` formed
   exactly in integer arithmetic from the float shapes. The four terms have
   the same sign, so nothing cancels whether the counts or the shapes are
   the larger. The remaining logarithms and the Stirling errors are of
   moderate size. `h` is summed as a series for `|u| < 1/4`.
   `beta_binomial_pmf` and the sequential-sampling code of the same package
   use this kernel. A cross term `D` that is not representable raises
   `ValueError`.
8. **Counts of `beta_binomial_pmf`.** `sample_size` and `x` must be integers
   (a `bool` is refused), because the mass is a mass on the integers; the
   previous code evaluated a non-integral `x` through `lgamma`.

## Consequences

- **Refusals.** `fit_linear_model`, `fit_simple_linear_regression` and
  `fit_glm` raise `ValueError` where they returned wrong numbers (response
  scale of `1e-170` and below, which gave zero standard errors) or raised
  `OverflowError` (scale of `1e160` and above). The same refusal now applies
  at scales that gave a result of doubtful accuracy (`1e-160`, where the
  relative deviation was `2.0e-2`). The measured limit is `1e-150` to
  `1e150`: at `1e-160`, `1e-170`, `1e-200`, `1e-300`, `1e160`, `1e200` and
  `1e300` all three raise, and the fit is not returned. A caller that fitted
  a response of `1e-160` or smaller must rescale it first. The t tests
  accept scales from `1e-300` to `1e300` (item 5 of Context).
- **New refusals in the t tests.** A sample and a null (or two samples) that
  differ in scale by more than the double range, so that a quantity of the
  test is not representable, raise `ValueError`. `gauss_legendre_rule` of
  the testing helpers (private) raises `ValueError` for an order that is not
  an integer of at least 1. `beta_binomial_pmf` raises `ValueError` for a
  non-integral or boolean `x` or `sample_size`; this also applies to the
  sequential lot code that shares the kernel.
- **Values that change.** Ordinary regression output is bit for bit the
  same: on 200 seeded quadratic fits (response scales `1e-6` to `1e6`,
  constant offsets `0`, `3` and `1e3`) the coefficients, standard errors,
  residual sums of squares and `R^2` were identical in 200 of 200 fits, and
  so were the simple regression and the generalized linear model; the p
  values differed in 190 of 200 fits, by at most `5.96e-14` relative,
  through the tail change of item 6. For the t tests on 480 seeded datasets
  of each kind the one-sample statistic differs in 273 values (at most
  `5.1e-12` relative) and the p value in 405 (`9.7e-14`); the paired p value
  differs in 387 and the two-sample p value in 450 values (at most `2.1e-13`
  relative for the Welch and pooled tests), with the statistic unchanged;
  the interval bounds differ in about 107 to 142 values of each kind (at
  most `7.6e-13`); 1,090 of 4,800 Wilson and confidence-interval bounds
  differ, by at most `1.7e-13`. The one-sample effect size differs in 270 of
  480 values. These are changes in the last digits and in the p values of
  tail events.
- **Beta-binomial values.** `beta_binomial_pmf` returns values where it
  raised, and different values where the error was above `1e-10`; the change
  for counts up to a few hundred and shapes of order one is not measured.
- **Cost.** Not measured for the regression and the t tests.
- Not changed: when `fit_glm` raises for a failed step halving (the message
  only), the refusal of shifted polynomial designs by the rank check, the
  formulas of the tests and the intervals, the degrees of freedom, the
  equivalence margins, and the results of `paired_t_test` and
  `two_sample_t_test` statistics (they were within `1.3e-15` of exact and
  are unchanged). The two-sample numerator, `welch_satterthwaite_df` with
  extreme variances, the robust covariance and `variance_inflation_factors`
  are not rescaled.

## Verification

Each row was measured on the tree before this record and after it; the
references are the exact value or `mpmath` at 50 digits or more unless the
row says otherwise.

| Check | Before | After |
|---|---|---|
| `fit_linear_model`, 20-point fit, response times `s`, `s` from `1e-150` to `1e150` | correct (relative deviation at most `1.3e-15`) | correct (relative deviation at most `1.3e-15`) |
| Same, `s` of `1e-300`, `1e-200`, `1e-170` | standard errors `0`, `R^2` `nan` (`fit_simple_linear_regression`: residual sum of squares `0.0`, `R^2` `1.0`; `fit_glm`: standard errors `0`, `converged` true) | `ValueError` (not representable) |
| Same, `s = 1e-160`, relative deviation of coefficients and standard errors | `2.0e-2` | `ValueError` (not representable) |
| Same, `s` of `1e160`, `1e200`, `1e300` | `OverflowError` | `ValueError` (not representable) |
| `fit_linear_model`, `y = 1e12 + 2 x + e`, 30 points, relative error of the standard errors | `9.0e-5` | `3.0e-16`, `4.4e-16` |
| Same, residual sum of squares, `R^2`, slope | `1.8e-4`, `7.8e-8`, `2.7e-6` | `1.1e-15`, `0`, `0` |
| `fit_simple_linear_regression`, same data, residual sum of squares | `9.1e-5` | `1.3e-16` |
| 200 seeded quadratic fits, coefficients, standard errors, residual sums of squares, `R^2` identical | not applicable (reference run) | 200 of 200 |
| `one_sample_t_test`, offset `1e8`, `1e12`, `1e15`, relative error of the statistic | `1.0e-7`, `1.41e-3`, `4.0` | `2.1e-16`, `2.1e-16`, `0` |
| Same, offset `1e15`, statistic and p value | `0.6367598303280598`, `0.5318789211` | `0.127351966065612`, `0.9000000131` |
| `one_sample_t_test` and `two_sample_t_test`, data times `s` of `1e-300`, `1e-170`, `1e-160`, `1e-150`, `1e150`, `1e155`, `1e160`, `1e300` | `ValueError`, `ZeroDivisionError` or `OverflowError` at 8 of 8 scales for at least one test | `0.772819088741` and `0.749714254928` at all 8 scales |
| `wilson_score_interval(3, 10)`, lower bound, relative error at `c = 1 - 1e-6`, `1 - 1e-12` | `7.4e-12`, `3.91e-6` | `1.1e-15`, `1.49e-15` |
| Same, `c = 0.5`, `0.95` | `1.0e-16`, `2.3e-16` | `1.0e-16`, `2.3e-16` |
| Cauchy two-sided tail at `t = 1e155`, `1e200`, `1e300`, relative error | `0.0` (relative error `1`) at all three | `1.0e-14`, `3.5e-14`, `4.6e-14` |
| Cauchy tail at `t = 1e-8`, relative error | `6.4e-9` | `0` |
| `student_t_sf` with `nu = 2` at `t = 1e155`, `1e160`; `nu = 0.5` at `t = 1e200` | `0.0`, `0.0`; `0.0` | `1e-310`, `1e-320`; `6.41401950828454e-101` |
| `f_sf(1e307, 100, 0.5)` | `0.0` | `1.3846763333834257e-77` |
| `1 - p` at `(t, nu)` of `(1e-4, 1e8)`, `(1e-6, 40)`, `(1e-8, 3)`, relative error | `5.4e-2`, `1.8e-3`, `1.0` (value `0`) | `2.4e-13`, `5.3e-11`, `6.9e-9` (limited by the rounding of `p`) |
| `student_t_two_sided_p(0.01, 40)`, relative error | `1.78e-13` | `3.19e-17` |
| Grid of 12 values of `t` by 9 values of `nu`, and 9 values of `F` by 7 pairs of degrees of freedom (12 points skipped where the reference is below `1e-100` or does not converge), worst relative error of the t tail | `4.28e-6` at `(1e-4, 1e8)` | `6.37e-13` at `(2, 1e4)` |
| Same grid, worst relative error of `f_sf` | `1.56e-7` | `4.15e-15` |
| `beta_binomial_pmf`, 600 seeded cases, cases with an absolute error of the log mass above the larger of `1e-10` and `1e-12` times its magnitude | 204 of 590 evaluated, 10 raise | 0 of 600, none raise |
| Same, largest error over that bound | `1.9e10` times the bound (absolute error `1.9`) | `0.026` times the bound |
| `beta_binomial_pmf`, `x = 10`, `n = 16`, shapes `(8e14, 7e13)`, relative error | `1.86e-3` | `5.8e-15` |
| `beta_binomial_pmf`, `x = 5`, `n = 10`, shapes `1e300` and `1e300` (exact `0.24609375`) | `1.0` | `0.2460937499999721` |
| `tests/test_assurance_regression_scale.py` | 19 failed, 5 passed, 14 subtests passed | 11 passed, 27 subtests passed |
| `tests/test_assurance_t_tests.py` | 36 failed, 11 passed, 27 subtests passed | 11 passed, 63 subtests passed |
| `tests/test_assurance_sampling_tails.py` | 40 failed, 6 passed, 156 subtests passed | 7 passed, 211 subtests passed |

The beta-binomial test is in `tests/test_assurance_inverse_bayes.py`
together with tests of other records. It was not run for this record; the
beta-binomial rows come from a script of 600 seeded cases and a second
script of selected shapes, each run on the tree before and after.

## References

- [REF-STUDENT-1908] and [REF-CASELLA-BERGER-2002, Chapter 8] for the t
  statistic; [REF-WELCH-1947] for the unequal-variance test;
  [REF-SCHUIRMANN-1987] for the equivalence test.
- [REF-WILSON-1927] and [REF-NEWCOMBE-1998] for the score interval.
- [REF-MONTGOMERY-PECK-VINING-2021, Chapter 3] for the linear model and
  [REF-MCCULLAGH-NELDER-1989, Chapter 2] for the generalized linear model;
  [REF-GOLUB-VANLOAN-2013, Chapter 5] for the least-squares factorization
  and [REF-HIGHAM-2002, Chapter 4] for the summation used in the numerators;
  [REF-CHAN-GOLUB-LEVEQUE-1983] for the shifted sums of squares.
- [REF-NIST-DLMF-BETA, Section 8.17] for the incomplete beta function and
  its series at a small argument; [REF-LOADER-2000, Equation 4] for the
  Stirling form used by the beta-binomial mass; [REF-JKB-2005, Chapter 6]
  for the beta-binomial law.
- [EQ-INF-T-001], [EQ-INF-CI-TMEAN-001], [EQ-INF-TOST-001],
  [EQ-INF-CI-WILSON-001], [EQ-DIST-T-001], [EQ-NUM-BETA-001],
  [EQ-NUM-BETA-003], [EQ-NUM-STIRLING-001], [EQ-MEAS-VOI-005] and
  [EQ-GLM-DEV-001].
- ADR-0482 for the incomplete beta pair, ADR-0030 for the regression and
  generalized linear models, and ADR-0349 for the tail parity records.
