# ADR-0484: Scale-free GUM propagation, covariance validity, and Sobol estimators that are shift invariant

- Status: Accepted
- Date: 2026-12-07

## Context

The uncertainty-propagation code was probed with inputs whose scale or
offset is far from one: contributions between `1e-150` and `1e150`,
covariance matrices that are not covariance matrices, and model outputs with
a large additive offset. Each defect below was reproduced on the previous
code before any change and has a test that fails on it. Severity follows
the scale of ADR-0481: P0 is a wrong result reported as valid with a
safety or decision impact, P1 a wrong result reported as valid, P2 a loss of
accuracy or a failure that is reported, P3 a minor matter.

1. **`welch_satterthwaite` and
   `UncertaintyBudget.effective_degrees_of_freedom` outside the ordinary
   scale (P1).** The effective degrees of freedom of the contributions
   `[s, 2s, 3s]` with degrees of freedom `[4, 5, 6]` do not depend on `s`;
   the value is `11.563421828908554`. The previous code returned `inf` with
   a coverage factor of `1.9599639845400536` at `s = 1e-150` and `1e-100`
   (the fourth powers underflow; the factor is `2.187971433437376`),
   `11.563471011746874` at `1e-80`, and raised `OverflowError` at `1e100`
   and `1e150`. A budget of two entries `s` and `2s` with degrees of freedom
   4 and 5 (exact `7.246376811594204`) returned `inf` at `1e-150` and
   `1e-100`, and raised `OverflowError` at `1e100` and `1e150`.
2. **`propagate_gum` accepted a matrix that is not a covariance matrix
   (P1).** For the model `x0 - x1` at `(5, 5)` the standard uncertainty was
   `0.0` for `[[1, 2], [2, 1]]` (not positive semidefinite),
   `[[1, 2], [0, 1]]` (not symmetric) and `[[0, 1], [1, 1]]` (a zero
   variance with a non-zero covariance). For `x0 + x1` the same matrices
   gave `2.449489742783178`, `2.0` and `1.7320508075688772`. A negative
   output variance was clipped to zero without a message.
3. **`monte_carlo_budget` at extreme output scale (P2).** The summary
   formed third and fourth powers of the deviations: `OverflowError` at an
   output scale of `1e77` and above, `ZeroDivisionError` at `1e-100` and
   below. The skewness and kurtosis are scale free.
4. **The finite-difference options of `propagate_gum` step a whole standard
   uncertainty (P2, documentation).** `derivatives="symmetric"` and
   `"kragten"` return a secant slope over `x +/- u`. For `exp` at 0 with
   `u = 2` the exact `u(y)` is `2.0`; the options return
   `3.626860407847019` and `6.38905609893065`. For `sin` at 0 with
   `u = pi` the exact value is `3.141592653589793`; both options return
   `1.2246467991473532e-16`. Nothing in the documentation said so.
5. **Sobol estimators that depend on the output mean or scale (P1).**
   `estimate_sobol_indices` with `estimator="saltelli2002"` or
   `"sobol2007"` is not invariant under adding a constant to the model.
   For `x0 + 2 x1 + offset` on 4000 grid points (exact first-order indices
   `0.2, 0.8, 0`), the first index was `17533976.7` (`saltelli2002`) and
   `-1593.9` (`sobol2007`) at an offset of `1e6`, and `1.75e19` and
   `-1.59e9` at `1e12`, with no warning. The default `saltelli2010`
   differed from its zero-offset value by `3.5e-8` at `1e12`.
   `"martinez"` raised `ZeroDivisionError` at an output scale of `1e-150`
   and returned zeros at `1e150`.
6. **No statement of sampling error (P2).** `SobolResult` carried the
   indices and no measure of their uncertainty, so an index of `0.03` and
   an index of zero could not be told apart from noise.

## Decision

1. **One rescaling helper for the Welch-Satterthwaite sums.** The effective
   degrees of freedom `nu_eff = u_c^4 / sum_i (u_i^4 / nu_i)` are
   unchanged when every contribution is multiplied by one factor. The
   private helper `_power_of_two_exponent` returns the binary exponent of
   the largest contribution, or zero when it lies within `2^-200` to
   `2^200`. The contributions are multiplied by the exact power of two
   `2^-e` before any power is formed, and the combined uncertainty is
   multiplied back by `_unscale_uncertainty`, which raises `ValueError`
   when the result is not a representable positive double.
   `welch_satterthwaite` and
   `UncertaintyBudget.effective_degrees_of_freedom` use the same helper
   (the budget also with its correlation rows). A multiplication by `2^-e`
   is exact, and the ordinary range takes the previous code path.
2. **A covariance is checked on its correlation matrix.** `propagate_gum`
   forms `r_ij = s_ij / (u_i u_j)`, so the test does not depend on the unit
   of any input. The matrix is accepted when `|r_ij - r_ji| <= 1e-12`,
   every row of a zero variance is zero, and the correlation matrix is
   positive semidefinite under `cholesky_semidefinite`. The tolerance
   `1e-12` is about 4500 units of double-precision roundoff: above the
   rounding of a covariance assembled by the caller, far below any real
   violation. Perfectly correlated inputs (`[[1, 1], [1, 1]]`) have a
   singular covariance and stay accepted. After the sandwich product, an
   output variance below `-1e-12 sum |J_i J_j s_ij|` (plus the absolute
   second-order terms for `order=2`) raises `ValueError`; a smaller
   negative value is rounding and is clipped to zero as before.
3. **The Monte Carlo summary is formed from rescaled deviations.**
   `monte_carlo_budget` divides the deviations from the mean by an exact
   power of two when their largest magnitude lies outside `2^-200` to
   `2^200`, forms `V = sum d^2 / (M - 1)`, the skewness
   `sum d^3 / M / P^(3/2)` and the kurtosis `sum d^4 / M / P^2` with
   `P = sum d^2 / M` on the rescaled values, and scales `u(y)` back. The
   ratios do not depend on the unit; ordinary data take the previous path.
4. **The finite-difference options are documented as secant slopes.** The
   docstring of `propagate_gum` states that `"symmetric"` and `"kragten"`
   are valid when the model is close to linear over one standard
   uncertainty, gives the two measured examples above, and names the
   alternatives: the default `"autodiff"`, `order=2`, and
   `monte_carlo_budget`. No detector was added.
5. **Sobol outputs are rescaled and centred before the estimator.** When
   the largest output magnitude lies outside `2^-200` to `2^200`, every
   output is multiplied by `2^-e`, and the reported `output_variance` is
   multiplied back by `2^(2e)`; a variance that is not a positive finite
   double is a `ValueError`. The sums of `"saltelli2002"` and
   `"sobol2007"`, which contain the output mean times a zero-mean
   quantity, are formed from outputs minus the mean `c` of the pooled
   `y_A` and `y_B`. When `|c|` exceeds `2^20` times the largest deviation
   from `c`, the mean of the deviations is subtracted as a second
   constant, because the rounded `c` is wrong by up to half a unit in the
   last place of `c`. The default `"saltelli2010"` already centres `y_B`
   on the pooled mean and receives the same second constant. The
   estimators `"jansen"`, `"martinez"` and `"janon"` depend on centred
   differences only and are evaluated on the raw outputs unless the outputs
   are rescaled.
6. **Delta-method standard errors.** Each index is a ratio of two means
   over the `N` rows, `R = mean(q) / mean(v)`, and
   `se(R) = sd(q - R v) / (sqrt(N) mean(v))` with `sd` the sample standard
   deviation (divisor `N - 1`). `SobolResult` gains the appended fields
   `first_order_standard_errors` and `total_effect_standard_errors`, one
   value per input, empty tuples by default. The row terms are, with `y_A`,
   `y_B`, `y_i` the outputs of the pick-freeze design and `m_A` the mean of
   `y_A`:

   | Estimator | First-order `q` | Total `q` | `v` |
   |---|---|---|---|
   | `saltelli2010` | `y_B (y_i - y_A)` | `(y_A - y_i)^2 / 2` | `(y_A^2 + y_B^2) / 2` |
   | `saltelli2002` | `y_B y_i - y_A y_B` | `y_A y_i - 2 m_A y_A` | `(y_A - m_A)^2` |
   | `sobol2007` | `y_B (y_i - y_A)` | `y_A (y_A - y_i)` | `(y_A - m_A)^2` |
   | `jansen` | `(y_B-y_i)^2 / 2` | `(y_A-y_i)^2 / 2` | `(y_A-m_A)^2` |
   | `janon` | `a b` | `a b` | `(a^2 + b^2) / 2` |

   The first-order term of `saltelli2010` uses `y_B` centred on the pooled
   mean. For `saltelli2002` the total index is `1 - mean(q) / mean(v)`, and
   for `jansen` the first-order index is `1 - mean(q) / mean(v)`, so the
   ratio passed to the formula is `1 - index`; for `janon` the pair is
   `(y_B, y_i)` for the first-order index and `(y_A, y_i)` for the total,
   centred on the pooled mean of the pair, and the total index is `1 -
   ratio`. `"martinez"` is a correlation, not a ratio of means, and keeps
   empty tuples. The errors cover the sampling noise of the design only,
   treat the rows as independent, and omit the `O(1/N)` bias of a ratio.
7. **A constant output stays a `ValueError`.** If rescaled outputs
   underflow so that a pair looks constant, the message says that the
   outputs span more orders of magnitude than the sums resolve.

The normalisation of the output variance was not touched. The estimators
other than the default report the sample variance of `y_A` with divisor
`N - 1` (as the R package `sensitivity` does); the default reports the
population variance of the pooled `2N` outputs. `"saltelli2002"` forms its
first-order numerator as `sum(y_B y_i) / (N - 1) - sum(y_A y_B) / N`, two
means with different divisors. For an input without effect `y_i` equals
`y_A`, and the numerator is `sum(y_A y_B) / (N (N - 1))` instead of zero.
That value is a deviation of order `1/N` from zero, not a sampling error,
and the delta-method error does not contain it. On a model `5 + x0 + 2 x1`
with `N = 1000` and 30 seeds the third input (no effect) gave a largest
`|S_3|` of `7.08e-5` against a largest standard error of `2.4e-6`, and in
the 100-seed run its interval `S_3 +/- 1.96 SE` contained zero in none of
the 100 runs. `"saltelli2010"` and `"sobol2007"` return exactly zero for
that input.

## Consequences

- New refusals: `propagate_gum` raises `ValueError` for a covariance that
  is not symmetric, not positive semidefinite, or has a non-zero entry in
  the row of a zero variance, and for an output variance that is negative
  beyond rounding. A covariance that violated these conditions by more than
  `1e-12` of `u_i u_j` and was accepted before is now refused.
  `welch_satterthwaite` returns the value where it raised
  `OverflowError` or returned a wrong one, and raises `ValueError` only
  when the combined uncertainty itself is not a representable double. The
  Sobol functions raise `ValueError` when scaled outputs underflow, or when
  the variance is not representable.
- The default estimator is still `"saltelli2010"`, and its results are
  unchanged for ordinary data: bit-identical in the checks below, and
  different only when the offset of the output is above `2^20` times its
  spread or its magnitude is outside `2^-200` to `2^200`, where the old
  value had lost digits.
- Changed values: `"saltelli2002"` and `"sobol2007"` return different
  indices for every model, not only for large offsets, because the sums are
  centred. On 500 seeded rows the largest change of an index was `7.1e-2`
  (Ishigami), `2.4e-2` and `2.7e-2` (`5 + x0 + 2 x1`) and `8.3e-5` (`x0 + 2
  x1 + x0 x2` on `[-pi, pi]`). `"jansen"`, `"martinez"` and `"janon"` return
  bit-identical results whenever the outputs are within `2^-200` to `2^200`;
  the default does so while the offset is below `2^20` times the spread
  (read from the code, and checked bit for bit on three models with `N =
  500` and offsets up to 5). For an offset above that ratio the default
  changes in the last digits: the gap to the zero-offset value fell from
  `3.5e-8` to `0` at an offset of `1e12`.
- New fields: `SobolResult.first_order_standard_errors` and
  `total_effect_standard_errors` (appended, default empty). Whole-object
  comparisons and digests of a `SobolResult` change; every older field is
  bit-identical for the default, `"jansen"` and `"martinez"` on the
  recorded Ishigami workload. The stored digest of that workload in
  `tests/test_hot_path_equivalence_sampling.py` changed from
  `a9a9a205b951c54a` to `e8be89dee622ba5d`, and only because of the two new
  fields: the digest of the old fields alone is `a9a9a205b951c54a` on the
  new code.
- No change of cost for ordinary data. The standard errors add a pass over
  the `N` rows per input; no model evaluation is added.
- Not changed: `welch_satterthwaite_correlated` still forms fourth powers
  of the contributions: for two contributions with correlation 0.3 it
  returns `inf` at a scale of `1e-100` and raises `OverflowError` at
  `1e100`. `UncertaintyBudget.combined_variance` still overflows when a
  contribution is above about `1e154`: at `1e155` it returns `inf` for the
  variance and for the standard uncertainty (the effective degrees of
  freedom of the budget are rescaled and do not use it). The finite-
  difference options of `propagate_gum` have no detector for a non-linear
  model. `"martinez"` has no standard error, and no standard error is
  given for second-order indices. The output-variance divisors differ
  between the default and the other estimators, as described above.

## Verification

References are exact rational arithmetic, 80-digit mpmath, or closed forms
(linear model indices `0.2, 0.8, 0`; Ishigami `S = (0.3139, 0.4424, 0)`,
`T = (0.5576, 0.4424, 0.2437)`). "Before" is the tree without these
changes.

| Check | Before | After |
|---|---|---|
| `welch_satterthwaite([s, 2s, 3s], [4, 5, 6])`, `s = 1e-150` and `1e-100` | `inf`, factor `1.9599639845400536` | `11.563421828908554` to `11.563421828908558` |
| Same, `s = 1e-80` | `11.563471011746874` | `11.563421828908563` |
| Same, `s = 1e100` and `1e150` | `OverflowError` | `11.563421828908556`, `11.563421828908549` |
| Budget `s, 2s`, dof 4 and 5, `s = 1e-150` to `1e150` | `inf` or `OverflowError` | `7.246376811594201` to `7.246376811594204` |
| `propagate_gum` for `x0 - x1`, three invalid covariances | `0.0` | `ValueError` naming the cause |
| `[[1, 1], [1, 1]]` (perfect correlation) | `0.0` and `2.0` | `0.0` and `2.0` |
| `monte_carlo_budget`, scale `1e-150` and `1e-100` | `ZeroDivisionError` | `u/s = 1.020199247789591`, kurtosis `3.714493003502408` |
| `monte_carlo_budget`, scale `1e77` to `1e150` | `OverflowError` | `u/s` between `1.0201992477895907` and `1.020199247789591` |
| 926 ordinary-scale results (300 `welch_satterthwaite`, 300 budgets, 25 Monte Carlo summaries, 301 `propagate_gum`), hex floats | reference | all 926 identical |
| `propagate_gum` `exp` at 0, `u = 2`: `autodiff`, `symmetric`, `kragten` | `2.0`, `3.626860407847019`, `6.38905609893065` | same values, now documented |
| Linear model, saltelli2002 first index, offset `1e6` and `1e12` | `17533976.7`, `1.75e19` | `0.196470410` at both (gap to offset 0 at most `1.55e-13`) |
| Same, sobol2007 | `-1593.9`, `-1.59e9` | `0.196472012` at both |
| Same, saltelli2010, offset `1e12` | gap `3.5e-8` | gap `0` |
| Same, martinez, scale `1e-150` and `1e150` | `ZeroDivisionError`; zeros | `0.184024211` (gap at most `1.1e-16`) |
| Delta-method error against the spread of the index, 5 estimators, Ishigami, `N = 2000`, 100 seeds | no error available | mean SE / SD from `0.912` to `1.137` |
| Same, `+/- 1.96 SE` contains the closed form | not available | 91 to 97 of 100 runs per index |
| Linear model `N = 1000`, 100 seeds, inputs with an effect | not available | coverage 92 to 98 of 100; mean SE / SD `0.956` to `1.105` |
| Inert input, saltelli2002, 30 seeds, `N = 1000` | not measured | largest `|S_3|` `7.08e-5`, largest SE `2.4e-6` |
| `tests/test_assurance_gum_scale.py` | 23 failed, 7 passed | 13 passed, 32 subtests |
| `tests/test_assurance_sobol_estimators.py` | 21 failed, 5 passed | 9 passed, 88 subtests |
| `tests/test_hot_path_equivalence_sampling.py` | 21 passed, 9631 subtests | 22 passed, 9631 subtests (stored digest of `sobol_ishigami` replaced for the two new fields; a new test asserts the digest of the six original fields, unchanged) |
| `tests/test_hot_path_equivalence_wave3.py` (frozen implementation; narrowed to the four unchanged estimators) | not run | 19 passed, 737 subtests |
| `tests/test_sobol_estimators_and_taylor.py` | not run | 20 passed, 20 subtests |

The Ishigami interval check in the table is the pre-agreed acceptance of
the standard errors (mean SE within 25 percent of the spread, coverage of
at least 88 of 100); the measured numbers pass it and the acceptance was not
loosened. The related GUM test files pass as a group: 101 passed, 50
subtests.

## References

- [REF-JCGM-100-2008, Annex G.4] for the Welch-Satterthwaite formula and
  [EQ-MEAS-GUM-002]; [REF-JCGM-102-2011] and [EQ-MEAS-GUM-003] for the law
  of propagation with a covariance, which presupposes a covariance matrix.
- [REF-JCGM-101-2008] for the sample moments of a Monte Carlo summary.
- [REF-SALTELLI-2010], [REF-SALTELLI-2002], [REF-SOBOL-ETAL-2007],
  [REF-JANSEN-1999], [REF-BAUDIN-ETAL-2016] and [REF-JANON-ETAL-2014] for
  the six estimators ([EQ-SENS-EST-001] to [EQ-SENS-EST-007]);
  [REF-R-SENSITIVITY] for the divisors of the non-default estimators.
- [REF-ISHIGAMI-HOMMA-1990] for the Ishigami function.
- ADR-0479 and ADR-0481 for the severity scale and the exact power-of-two
  rescaling used elsewhere in the library.
