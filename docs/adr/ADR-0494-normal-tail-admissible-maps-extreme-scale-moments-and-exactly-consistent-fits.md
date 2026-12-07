# ADR-0494: Normal tail, admissible maps, moment sums at extreme scale and exactly consistent fits

- Status: Accepted
- Date: 2026-12-07

## Context

The external evaluation round left a group of observations on the core
layer, the streaming moments, the linear model and the stopping rules of
four solvers that had not been reproduced. Each was run again on the code
before this record, against an independent reference: a closed form, exact
rational arithmetic on the binary64 inputs, or mpmath at 50 digits.
Severity follows ADR-0481: P1 is a wrong result reported as valid, P2 a
loss of accuracy or a failure that is reported, P3 a documentation defect.

1. **`normal_cdf` lost three digits in the lower tail (P2).**
   `core._scalar.normal_cdf(z)` evaluated `erfc(-z / sqrt 2) / 2` with the
   argument rounded once. Because the derivative of `erfc(u)` is
   `-(2 / sqrt pi) exp(-u^2)`, a rounding of `u` by half a unit changes
   `erfc(u)` by a relative amount of about `2 u^2` units. Over 4000 points
   of `[-37.5, 8]` the largest relative error was `1.9e-13`, and `1.17e-13`
   at `z = -30`.
2. **`is_admissible` accepted a wrong map when the values were small
   (P2).** The comparison used `|u - v| <= rtol max(1, |u|, |v|)`, an
   absolute floor of `rtol`. For the values `(1e-20, 2e-20, 3e-20)` the
   image `(2e-20, 5e-20, 6e-20)` was accepted as a similarity (ratio
   scale), and `(1e-20, 2.5e-20, 3e-20)` as an affine map (interval scale)
   and as the identity (absolute scale). The decision depended on the unit
   in which the values were written.
3. **`dot_unchecked` was documented as correctly rounded (P3).** It rounds
   each product to a double and sums the rounded products exactly. For
   `(1 + 2^-30, 1) . (1 - 2^-30, -1)` the exact value is `-2^-60` and the
   function returns `0.0`.
4. **`RunningMoments` overflowed and underflowed in its central sums
   (P2).** The sums of squared, cubed and fourth-power deviations were
   kept in the unit of the data. For four values near `1e160` the variance
   and the standard deviation were `inf` and the skewness `nan`, although
   the standard deviation `1.118e160` is representable. For values near
   `1e-160` the standard deviation was `1.1180277652984981e-160` against
   the exact `1.1180339887498948e-160` (relative error `5.6e-6`, from a
   subnormal sum of squares) and the skewness raised `ZeroDivisionError`.
   For the two values `+-max` of binary64 the mean was `-inf`. On
   pseudo-random data rescaled by a power of ten the relative error of the
   standard deviation was `inf` at `1e160` and `1e300`, `1.0` at `1e-300`
   and `1.05e-3` at `1e-160`.
5. **A saved `WeightedRunningMoments` did not restore at extreme weight
   scales (P1).** The live accumulator was already independent of the
   weight unit; `to_state` wrote the sums in the unit of the weights. For
   four observations with weights of order `1e-170` the restored object
   raised `ZeroDivisionError` in the effective sample size (the sum of
   squared weights was written as zero); with weights of order `1e170` it
   returned an effective sample size of `0.0` (the sum was written as
   `inf`). The exact value is `45 / 13 = 3.4615384615384617`. No error was
   raised on loading.
6. **`fit_linear_model` reported statistics of rounding noise on exactly
   consistent data (P2).** For `y = 1 + 2 x`, `x = 0, ..., 5`, the residual
   sum of squares was `3.94e-31` (two residuals of `-4.4e-16`), and
   everything derived from it was a function of that noise: standard
   errors `2.3e-16` and `7.5e-17`, `t` values `4.4e15` and `2.7e16`,
   `F = 7.1e32`, Cook's distances `2.31` and `0.59` for the first two
   observations, a studentized residual of `nan` and one of `-2.71`,
   log-likelihood `206.9`. A reader of the influence diagnostics saw two
   influential outliers in data that lie on a line.
7. **`lsqr` stops at `condition_limit` with `converged=True` (P2).** For
   the 6 by 6 Hilbert matrix, right-hand side of ones and
   `condition_limit=10` the run stops after 3 iterations at a point whose
   relative distance from the solution is `0.999997`. The result has
   `stop_reason="condition_limit"`, `status="singular"`, `succeeded=False`
   and `converged=True`.
8. **Four optimizers report convergence at the start when the objective
   is small (P1).** `minimize_lbfgs`, `minimize_bfgs`, `minimize_sqp` and
   `minimize_interior_point` test the gradient or the first-order residual
   against an absolute tolerance. For Rosenbrock's function multiplied by
   `1e-12`, from `(-1.2, 1)`, all four return a converged status at
   iteration 0, at distance `2.2` from the minimiser; with the factor
   `1e-8` they iterate and return a converged status at distances between
   `0.21` and `0.59`. A convex quadratic gives the same picture (`1.02` to
   `1.52` at `1e-12`, `0.017` to `0.87` at `1e-8`). With the factor `1`
   every run ends within `4.4e-9` of the minimiser.
9. **Two optimizers report a failure at a correct point when the objective
   is large (P2).** With the factor `1e8`, `minimize_sqp` ends with
   `stagnation` on Rosenbrock (distance `1.2e-15`) and `breakdown` on the
   quadratic (distance `3.3e-11`); with `1e12` its line search fails at
   the start. `minimize_bfgs` returns `converged=False` on Rosenbrock
   times `1e12` at distance `6.0e-15`. `minimize_lbfgs` and
   `minimize_interior_point` converge to the minimiser at both factors.

## Decision

1. **`normal_cdf` corrects the rounding of its argument.** The product
   `-z (1 / sqrt 2)` is formed with its exact rounding error (Dekker's
   product with a Veltkamp split, and `1 / sqrt 2` held as a double plus a
   correction of `-4.83e-17`), and the first-order term
   `(2 / sqrt pi) exp(-p^2) d` is subtracted from `erfc(p)`. Arguments
   beyond `1e150` in magnitude and non-finite arguments take the previous
   expression, where `erfc` is already 0 or 2.
2. **`is_admissible` compares relative to the values.** The absolute and
   ratio checks compare each value with its predicted image to `rtol` of
   the larger of the two magnitudes; the interval check to `rtol` of the
   largest image magnitude, because an affine image can pass through zero.
   There is no floor of one.
3. **The docstring of `dot_unchecked` states what is computed**: the exact
   sum of the rounded products, an error bound of `u sum |a_i b_i|`, and
   the example of item 3. The code is unchanged.
4. **`RunningMoments` keeps its central sums in a scaled unit.** The mean
   offset and the sums are held divided by `2^s`, `2^(2s)`, `2^(3s)` and
   `2^(4s)`. `s` is chosen when the first non-zero offset from the first
   value arrives: zero when the binary exponent of that offset is within
   `+-100`, that exponent otherwise; it is moved up when a later offset
   exceeds the current unit by more than `2^128`. With `s = 0` and offsets
   below `2^128` the previous arithmetic is used, so ordinary data follow
   the previous code path. A power of two is an exact rescaling. `merge`
   brings both sides to a common exponent first.
   `standard_deviation`, `skewness` and `excess_kurtosis` are formed from
   the scaled sums. `variance` and `sum_of_squared_deviations` are
   returned in the unit of the data; when that value exceeds the largest
   double they raise `ValueError` ("... exceeds the largest double")
   instead of returning `inf`. The saved state gains an optional field
   `scale_exponent`, written only when `s` is not zero; a state without it
   loads as before, and a state whose sums were written as `inf` by the
   previous code still loads and is written back unchanged.
5. **`WeightedRunningMoments.to_state` also writes the sums as they are
   kept.** The accumulator already holds its weights divided by a power
   of two when they are far from one. When that exponent is not zero, four
   optional fields (`weight_exponent`, `scaled_total_weight`,
   `scaled_squared_weight`, `scaled_s`) are written next to the plain
   ones and restore the accumulator exactly. They are written together or
   not at all. A state without them loads as before; a state with some of
   them, or with values that contradict the plain fields, is refused with
   `AccumulatorStateError`.
6. **An exactly consistent fit is reported by convention, not from
   noise.** When the residual sum of squares is at most
   `(16 eps)^2 sum w_i y_i^2`, `fit_linear_model` sets the residual sum of
   squares, the residual variance, the standard errors and the covariance
   to zero; `r_squared` is one; `f_statistic` is `inf` with a p-value of
   zero; each coefficient has `t = +-inf` (sign of the estimate) and
   `p = 0`, except a coefficient whose largest term is below `16 eps` of
   the response peak, which is zero to the resolution of the data and gets
   `t = 0`, `p = 1`. Standardized and studentized residuals and Cook's
   distances are `nan` (zero divided by zero); the log-likelihood is
   `inf` and AIC and BIC are `-inf`. Coefficients, fitted values,
   residuals and leverages are returned as computed. The factor 16 is a
   choice: the rounding noise of the QR solve is of the order of `eps`
   times the response norm, and a residual of `1e-12` relative is still
   treated as data.
7. **The `condition_limit` stop of `lsqr` is left as it is.** ADR-0385 and
   ADR-0440 document that `converged` stays `True` for this reason and
   that `status` and `succeeded` report it. Inverse-problem callers use
   the limit as a regularising stop and read the iterate on purpose. A
   test now pins `status="singular"` and `succeeded=False` for the case of
   item 7.
8. **The stopping tests of the four optimizers are not changed here.** An
   absolute tolerance on the gradient is the documented criterion of each
   routine, and a caller can state the scale through the tolerance
   argument. Making the default scale-free (a tolerance relative to the
   gradient at the start, or a scaling of the objective) changes the
   result and the iteration count of every existing call and has its own
   failure, a start close to the minimiser that can never reduce the
   gradient by the factor asked for. That is a change of interface to be
   decided on its own. Until then items 8 and 9 are open, and item 8
   counts against a release under the rule that a wrong result reported as
   valid blocks it.

## Consequences

- Changed values: `normal_cdf` in the lower tail, by up to `1.9e-13`
  relative. Every caller of `core._scalar.normal_cdf` sees it.
- `is_admissible` now refuses maps that differ from an admissible one by
  more than `rtol` relative when the values are below one in magnitude.
  For the absolute and ratio scales the decision is unchanged when either
  compared value is at least one in magnitude. For the interval scale the
  tolerance is now relative to the largest image and no longer to each
  pair, which is looser for the small images of a map with a large range.
  A caller that relied on the floor to accept values that are zero up to
  noise (`0` against `1e-12`) now gets `False` for the absolute and ratio
  scales.
- `RunningMoments.variance` and `sum_of_squared_deviations` raise where
  they returned `inf`. Two tests of the saved-state format had pinned the
  overflow (`m2` and `m4` written as `inf` for `(1e300, -1e300, 5)` and
  `(1e80, -1e80, 3)`); they now assert finite sums with a positive
  `scale_exponent`, an exact round trip, and that a state holding `inf`
  from the previous code still loads. Results on ordinary data are
  bit-identical: a digest of mean, variance, skewness and excess kurtosis
  over the same pseudo-random samples is the same before and after.
- `fit_linear_model` returns `inf`, `0` and `nan` where it returned finite
  numbers for an exactly consistent fit. Code that formats or compares
  these fields must expect them. A fit with real noise, however small, is
  unchanged as long as its residual sum of squares exceeds the threshold.
- Not changed, and measured to be identical before and after: every
  number of items 7, 8 and 9.
- Not covered: `WeightedRunningMoments` on data (as opposed to weights)
  at extreme scale, which still returns a variance of `inf` for four
  values near `1e160` where `RunningMoments` now refuses; the 33 other
  places in the package that evaluate `0.5 erfc(-...)` directly instead
  of calling the core function; and the other regression routines, which
  were not examined for the exactly consistent case.

## Verification

Before is the code preceding this record; the test file was run against
both trees.

| Check | Before | After |
|---|---|---|
| `normal_cdf`, largest relative error over 4000 points of `[-37.5, 8]`, mpmath at 50 digits | `1.9e-13` | `5.2e-16` |
| `normal_cdf(-30)`, relative error | `1.17e-13` | `0` (the correctly rounded value) |
| `is_admissible`, three wrong maps at `1e-20` | accepted | refused |
| `is_admissible`, right maps at `1e-20`, and an affine map onto values near `1e9` | accepted | accepted |
| `is_admissible`, nine maps at the units `2^-200` to `2^200` | the answer depended on the unit for some maps | one answer per map |
| `RunningMoments`, standard deviation, relative error at `1e-300`, `1e-160`, `1e160`, `1e300` (push and merge) | `1.0`, `1.05e-3`, `inf`, `inf` | at most `4.1e-16` |
| `RunningMoments`, skewness and excess kurtosis, absolute error, same scales | `inf` | at most `1.3e-14` |
| `RunningMoments`, same quantities at `1e-20`, `1`, `1e40` | at most `2.7e-16` and `1.3e-14` | the same numbers |
| `RunningMoments`, mean of `+-max` | `-inf` | `8.988465674311579e307` |
| Effective sample size after a state round trip, weights of order `1e-170`, `1`, `1e170` | `ZeroDivisionError`, `3.4615384615384617`, `0.0` | `3.4615384615384617` three times |
| `fit_linear_model`, `y = 1 + 2 x`: `t` values, `F`, Cook's distances | `4.4e15` and `2.7e16`, `7.1e32`, `2.31` and `0.59` | `inf` and `inf`, `inf`, `nan` |
| `lsqr`, Hilbert 6 by 6, `condition_limit=10` | `status="singular"`, `succeeded=False`, `converged=True`, distance `0.999997` | unchanged |
| Four optimizers, Rosenbrock and quadratic times `1e-12`, `1e-8`, `1`, `1e8`, `1e12` | as in items 8 and 9 | unchanged |
| `tests/test_assurance_core_remainder.py` (26 tests; failed subtests are counted) | 42 failed, 14 passed | 26 passed |
| `tests/test_streaming_state.py` | passed, two tests asserting the overflow | 38 passed, the two tests rewritten |

## References

- [REF-DEKKER-1971] for the exact product by splitting, used in
  `normal_cdf`; [EQ-MEAS-QC-012] for the function evaluated.
- [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971] and [REF-STEVENS-1946] for the
  admissible transformations of the scale types.
- [REF-HIGHAM-2002, Chapter 3] for the error of an inner product whose
  products are rounded.
- [REF-WELFORD-1962], [REF-WEST-1979] and [REF-PEBAY-2008] for the
  one-pass and pairwise updates of the central sums that are now kept in
  a scaled unit.
- [REF-MONTGOMERY-PECK-VINING-2021, Chapter 3] for the statistics of the
  linear model that the exact-fit convention replaces.
- [REF-PAIGE-SAUNDERS-1982] for LSQR and its stopping rules;
  [REF-NOCEDAL-WRIGHT-2006, Chapters 6, 7, 18 and 19] for the quasi-Newton,
  SQP and interior-point methods and their termination tests.
- ADR-0385 and ADR-0440 for the status of the `condition_limit` stop;
  ADR-0481 for the severity scale; ADR-0485 for the response scaling of
  `fit_linear_model` that precedes this convention.
