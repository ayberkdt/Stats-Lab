# ADR-0500: Calibration, design, instrument and figure routines that were wrong away from the origin

- Status: Accepted
- Date: 2026-12-07

## Context

This record is the second half of the line-by-line reading that ADR-0499
describes. It covers the calibration models of `measurement`
(`measurement.calibration.calibration_models`,
`measurement.calibration.calibration_gain_quadratic`), the experimental
designs (`measurement.design.factorial.two_level`,
`measurement.design.optimal.classical`), the instrument models
(`measurement.signal.instruments`), the local approximation sampler of
`inverse` (`inverse.sampling.local_approximation`) and the foundation
figures (`visualization.foundation_plots`). Two faults recur. A least-squares
problem is solved in the monomial basis of the raw reference values, so the
answer is right near zero and wrong at `1000`; and a result is given where
the routine has not established what it states: a posterior interval from a
window that misses the posterior, a convergence flag for a reading no
reference gives, a figure title that the plotted data contradict. Each
finding was reproduced on the previous code before any change and has a test
that fails on it. Severity follows ADR-0481: P0 is a wrong answer reported
as success, P1 a wrong answer or a false refusal in ordinary use, P2 a loss
of accuracy or a misleading report, P3 a malformed-input or documentation
matter.

Foundation figures:

1. **A density that is infinite at a bound stopped the figure (P1).**
   `plot_continuous_functions(Gamma(0.5, 1.0), lower=0.0, upper=5.0)` raised
   `ValueError` with matplotlib's "Axis limits cannot be NaN or Inf"; the
   same for `Beta(0.5, 0.5)` on `[0, 1]`, the chi-square law with one
   degree of freedom and `Weibull(0.5, 1)`. Law and window are valid; the
   upper limit of the density axis was taken from the largest density,
   which is infinite.
2. **The Monte Carlo title said "narrows" whatever the interval did (P2).**
   `plot_monte_carlo_convergence` with half-widths `0.1` at `N = 100` and
   `0.4` at `N = 200` was titled "The 95% interval narrows 0x as N grows
   2x". A last width of zero gave a factor of more than two hundred digits,
   and two zero widths "narrows 0x".
3. **A fitted distribution function that is not a probability was drawn
   (P2).** `plot_fitted_cdf` with a model whose `cdf` returns NaN was titled
   "fit stays within D = 0.000 of the data"; a model returning `7.0` gave
   `D = 7.000` and one returning `-1.0` gave `D = 2.000`.
4. **A convergence order for a sequence that oscillates (P0).**
   `plot_refinement_convergence(1.0, 0.0, 0.5)` was titled "Error falls
   with observed order p = 1.00" with a Richardson value of `1`. The two
   differences have opposite signs, so the sequence is not monotone and
   has no observed order; one of the plotted errors was zero on a
   logarithmic axis.
5. **An efficiency gain of zero (P3).** `plot_efficiency_comparison`
   refused an infinite gain because it has no position on a logarithmic
   axis, and accepted zero, which has none either: the figure was titled
   "Dead is 0x as efficient as plain" and matplotlib warned about the axis
   limit.
6. **The window of an integer mass function (P2).**
   `plot_integer_pmf(Poisson(1.0), lower=800, upper=810)`, where every mass
   underflows to zero, was titled "Poisson mass peaks at k = 800". A window
   that starts below zero was refused with "lower must be non-negative",
   which the docstring did not state and which excludes laws on negative
   integers. The title named one peak when the largest mass is attained
   more than once: `Poisson(1.0)` on `0, ..., 3`, whose masses at 0 and 1
   are equal, was titled "Poisson mass peaks at k = 1", and the discrete
   uniform law on `0, ..., 6` "DiscreteUniform mass peaks at k = 0".
7. **Arguments of `plot_normal_pdf` (P3).** A `standard_deviations` of NaN
   or infinity raised "x must be finite" and `points=2.5` a `TypeError`
   from `range`; neither names the argument.

Calibration models:

8. **The slope posterior of a line through the origin with a tight prior
   (P0).** `origin_line_posterior([1, 2, 3], [1.0, 2.1, 2.9], [0.1] * 3,
   [4] * 3, prior_mean=1.0, prior_sd=1e-3)` returned the 95 % interval
   `(0.99802, 1.51998)`; a direct quadrature gives `(0.99802, 1.00194)`.
   With `prior_sd=3e-3` the upper end was `1.4909` (`1.00567`), with
   `prior_sd=2e-4` the mean was `0.99942` and the standard deviation
   `1.27e-5` (`1.00000` and `2.0e-4`), and `prior_mean=1.2, prior_sd=1e-3`
   raised `OverflowError`. The
   integration window was a fixed span around the least-squares slope and
   the density was referred to its value there, so a prior narrower than
   the likelihood, or centred away from the data, was missed or
   under-resolved.
9. **A double root was reported once or twice (P2).**
   `real_polynomial_roots([0.01, -0.2, 1.0])`, whose double root is `0.1`,
   returned `0.0999999996` and `0.1000000002`; `[0.09, -0.6, 1]` returned
   `(0.3,)`. `invert_polynomial_in_range` counts these roots, so a tangency
   could read as two solutions.
10. **Arithmetic errors in place of refusals (P3).**
    `poisson_goodness_of_fit([0, 1, 2], [10, 0, 0])` raised "math domain
    error" and frequencies of zero a `ZeroDivisionError`; `origin_line_fit`
    and `origin_line_posterior` with every reference zero raised
    `ZeroDivisionError`, and the posterior with empty lists "min() iterable
    argument is empty".
11. **Counts that are not integers were truncated (P2).**
    `poisson_jeffreys_posterior([2.7], [3])` equalled the call with `[2]`;
    a frequency of `2.9` became `2`, `logistic_ratio_fit` turned the
    outcomes `0.2` and `0.7` into zero, and `2.9` repeats of
    `origin_line_fit` became two.
12. **The variance prior was not validated (P2).**
    `variance_prior_scale_factor=-1` was accepted and a posterior
    returned; `variance_prior_shape=-5` or `0` was refused with "not
    contained in the integration window".
13. **`proportional_eiv_fit` and negative slopes (P3).** Data with a
    negative ratio were refused with "no positive ratio x / response; the
    slope is not identified". The slope is identified; the method is
    restricted to positive slopes, which neither the message nor the
    docstring said.
14. **Fits that failed on a rescaled copy of data they fit (P2).**
    `logistic_ratio_fit` with the covariate multiplied by `1e-100` raised
    `OverflowError`, by `1e150` `ZeroDivisionError`, by `1e-160` or `1e200`
    "no finite maximum-likelihood estimate (separation?)";
    `proportional_eiv_fit` raised
    `ZeroDivisionError` at `1e-160` and `OverflowError` at `1e100`;
    `origin_line_fit` raised `ZeroDivisionError` for a repeat standard
    deviation of `1e-80` and `OverflowError` for `1e80`.
15. **Monte Carlo refits that did not converge were not reported (P2).**
    `guenther_possolo_monte_carlo` used every refit whether or not it had
    converged and gave no count; `proportional_eiv_monte_carlo` passed on
    "no interior minimum" from a simulated data set without saying that the
    failure was a simulated one.

Experimental designs:

16. **Optimal-design values and certificates away from the origin (P0).**
    For the uniform design on `1000, ..., 1010`
    `design_criterion(d, polynomial_basis(3), "D")` returned `13.1208`
    (exact, in rational arithmetic, `12.9901`); with a quartic basis
    `34.32` (`21.2180`), and on `3000, ..., 3010` `-inf`.
    `d_optimal_design` on the candidates `1000, ..., 1010` with a cubic
    returned `converged=True` after one iteration with eleven support
    points and a satisfied equivalence check whose maximal standardized
    variance was `3.80`; by the Kiefer-Wolfowitz theorem that maximum is at
    least the number of parameters, four. The candidates `1e5 + i` with a
    quadratic were refused as singular although the exact log determinant
    is `6.6593`. The information matrix of the monomial basis was formed
    and Cholesky-factorised, which squares the condition number of the
    design.
17. **Effects of a design with entries other than -1 and +1 (P0).**
    `two_level_effects` of a `2^2` design with a centre run and
    `y = 3 A + 1` returned a coefficient of `2.4` for `A`; for
    `definitive_screening(6)` with `y = 3 A` it returned `2.3077`. The
    divisor was the run count, not the sum of squares of the column.
18. **A term listed twice (P2).** `terms=["A", "A", "B"]` gave the residual
    sequence `(2.160, 1.581, 3.742)` against `(2.160, 1.581, 1.0)` for
    `["A", "B"]`; `"AB"` with `"BA"` likewise.
19. **A pseudo standard error of zero reported as a result (P0).**
    `lenth_test([0, 0, 0.1, 5, 6])` returned `pse=0.0`, margins of zero
    and `active=(2, 3, 4)`. `[0, 0, 0, 5]` was refused, although the
    docstring gave "every contrast is zero" as the only refusal.
20. **`foldover` ignored invalid columns (P3).** The columns `[5]`, `[-1]`,
    `"0"` and `("A",)` returned the design unchanged.
21. **A full factorial as a fraction (P3).**
    `fractional_factorial(3, {}).resolution` raised "min() iterable
    argument is empty" and `defining_relation()` returned `"I = "`.
22. **`check_estimability` at extreme column scales (P2).** Columns
    multiplied by `1e-200` or `1e200` gave a rank of zero; a negative
    `rtol` was accepted.
23. **Wide factor ranges and tiny responses (P2).**
    `Factor(-1e308, 1e308).decode(0.0)` returned NaN.
    `column_randomization_test` with responses multiplied by `1e-310`
    returned a p-value of `1.0` where the unscaled data give `0.343`: the
    tie tolerance had an absolute floor of `1e-300`.
24. **Exact designs with repeated points and a ragged basis (P3).**
    `ExactDesign` accepted repeated support points, which its docstring
    calls distinct; `exchange_exact_design` with basis vectors of unequal
    length raised `IndexError`.
25. **`condensed` dropped a weight equal to the threshold (P3).** With
    weights `(0.5, 0.5)` and `min_weight=0.5` both points were removed; the
    docstring removes weights below the threshold.
26. **Unnamed failures of the basis and the criterion (P3).**
    `polynomial_basis` at `1e200` raised `OverflowError`; candidates at
    `1e-200` were called singular; `design_criterion(criterion=1)` raised
    `AttributeError`.

Quadratic gain calibration, instrument models and local approximation:

27. **`quadratic_gain_fit` away from the origin (P0).** For noise-free data
    `y = 3 + 0.7 (x - c) + 0.01 (x - c)^2` on the eleven points
    `c - 5, ..., c + 5` the quadratic coefficient was `0.010000039` at
    `c = 1e3`, `0.011231` at `c = 1e4` and `1.53e-5` at `c = 1e5`, with no
    warning; at `c = 1e6` the fit was refused with "the reference vectors
    do not span the design". The columns were divided by their maximum and
    the normal equations solved without centring.
28. **Inverse prediction reported convergence where no reference gives the
    reading (P0).** For the fit of `1 + 2 x + 0.5 x^2`, whose minimum is
    `-1`, `quadratic_gain_inverse_prediction` of the reading `-50`
    returned `x = -2.0` with a residual of `-49`, a zero Jacobian, a
    covariance and `converged=True`. Only the step size was tested.
29. **Term indices were truncated (P2).** `terms=[(0.5, 0.5)]` and
    `[(0.9, 0.9)]` were accepted as `((0, 0),)`.
30. **`rotation_matrix` for an axis of extreme magnitude (P2).** The axis
    `(1e200, 0, 0)` with angle `1.0` returned `cos(1)` times the identity,
    which is not a rotation; `(1e-200, 0, 0)` was refused with "axis must
    be non-zero"; a NaN axis or angle returned a matrix of NaN.
31. **Distinct codes counted with rounding to even (P0).**
    `resolution_assessment([0.5, 1.5, 2.5], 1.0)` returned
    `distinct_codes=2` and `spans_codes=False` for three readings one step
    apart, as it did for the readings of `Quantizer(1.0, offset=0.5)`.
    Readings of `1e300` with a step of `1e-10` raised `OverflowError`.
32. **Quantizer edges, saturation and the range of codes (P2).**
    `Quantizer(1.0).quantize(0.49999999999999994)` returned code `1`,
    whose bin `(0.5, 1.5)` excludes the reading; a clipped quantizer
    raised `OverflowError` for a reading of `1e300` where the last code is
    the answer; `code_probabilities(1e300, 1.0)` returned masses that sum
    to zero; a standard deviation of `1e12` steps would have enumerated
    about `7.8e13` codes. `fit_latent` with reversed bounds returned their
    midpoint as the estimate.
33. **`PolynomialResponse.inverse` (P3).** `grid=0` raised
    `ZeroDivisionError`, `grid=-1` `IndexError`; an empty range or a
    constant response was refused with "ambiguous inverse: 2001 roots".
34. **Arguments of the instrument models that were not checked (P3).**
    `ExposureOperator` accepted NaN weights and sizes that are not
    integers; `affine_observation_covariance` a NaN noise variance and an
    asymmetric covariance; `Backlash` a NaN width; `simulate` a negative
    `noise_sd`.
35. **Local approximation: a wrong name and squared distances (P2).**
    `local_approximation_metropolis(..., step=0.0)` and the
    delayed-acceptance variant raised "length_scales must be positive" for
    their argument `step`. `local_weighted_fit` raised `OverflowError` for
    length scales of `1e-160` and below, for points `1e160` apart and for
    `noise_std=1e-160`, and reported an infinite condition number for
    length scales of `1e200` or points `1e-200` apart.
36. **Inverse prediction stopped by the unit of the reference (P0).** The
    Newton iteration of `quadratic_gain_inverse_prediction` measured its
    step against `max(1, |x|)`. With references and coefficients of a fit
    rescaled so that the references are of order `1e-12`, the first
    iterate was returned with `converged=True` after one iteration:
    `1.5556e-12` where the root is `1.4641e-12`.
37. **The joint errors-in-variables fit stopped by the unit of the
    coefficients (P2).** `joint_eiv_gain_fit` measured the change of its
    coefficients against `max(1, |theta|)`. With readings multiplied by
    `1e-12` the Newton stage ended after one step with a gain of `2.15414`
    in units of the scale where the fit of the unscaled data gives
    `2.15660`.

## Decision

1. Points where the density is `+inf` are not drawn; the axis limit comes
   from the finite values and the subtitle says where the density is
   infinite. A density that is NaN or `-inf` is refused naming the point.
2. The title is formed from the two widths: it says by which factor, to
   three significant digits, the interval narrows or widens, that it keeps
   its width, that it shrinks to zero width, or that both widths are zero.
   The growth of `N` is written exactly when it is a whole number.
3. Every model value used, at the sample points, on the curve and at the
   upper end, must be a finite number in `[0, 1]` within a margin of
   `1e-9`; otherwise a `ValueError` names the model and the first such
   point.
4. A triple whose two differences have opposite signs is refused with a
   message that says the sequence oscillates. An error that is zero to
   working precision is refused, since it has no position on the
   logarithmic axis.
5. A gain must be positive and finite; the refusal names the entry. The
   docstring says so. Subnormal gains are drawn.
6. A window without representable mass is titled as such and makes no
   claim about a peak. Negative integers are admitted as bounds, and the
   axis of such a window is labelled "Value k", not "Count k"; a bound
   that is not an integer raises `TypeError`. A peak is named only when
   one count has the largest mass. Masses within `1e-9` of the largest,
   relatively, count as equal to it, since equal masses computed through
   logarithms differ in the last digits; the title then names the two
   counts, the run of counts, the number of counts, or says that the mass
   is the same at every count of the window.
7. `standard_deviations` must be a finite positive number and `points` an
   integer of at least two; each refusal names its argument.
8. The posterior is located before it is integrated. Every local maximum
   of the log density lies between the smallest and the largest of the
   prior mean and the ratios `mean(y_i) / x_i`; the log density is scanned
   there on a geometric ladder around every factor centre, and the largest
   value is refined by golden-section search, without assuming one mode.
   The window ends where the log density has dropped by 50 below the mode,
   the tails beyond are checked, the quadrature is split at the factor
   centres, and a panel that does not converge is a `ValueError`. The
   density is evaluated relative to the mode, as a function of the
   offset from it, so that a window far narrower than the slope is not
   rounded away. The tests compare with a 30-digit quadrature over prior
   standard deviations from `1e-8` to `1e3` and prior means on both sides
   of the data, and with the normal limit for prior standard deviations
   from `1e-11` to `1e-15` of the slope, where the previous code raised
   `OverflowError`.
9. One rule: a critical point where `|f| <= 1e-12 max|c|` is a root, and
   roots or such points with only flat critical points between them are
   one cluster, reported once at the critical point of smallest `|f|`.
   The docstring states the rule.
10. Each case is a `ValueError` that names the reason: a mean of zero,
    frequencies that are all zero or of the wrong length, references that
    are all zero, empty data.
11. A count that is not an integer value is refused. Floats with an
    integer value and booleans are accepted, as the docstrings now say.
12. Shape and scale factor are checked at entry: positive and finite, each
    with its own message.
13. The method is unchanged. The docstring states the restriction to
    positive slopes, and the refusal says so and gives the range of the
    references and the responses.
14. The logistic fit works in the covariate `(x - mean) / max|x - mean|`
    and maps its results back; the errors-in-variables fit scales the
    references, the responses and the uncertainties by their largest
    values; the line through the origin uses relative weights. A result
    outside the double range is a `ValueError` that names the magnitudes.
15. `GuentherPossoloMonteCarlo` has the new field `unconverged_refits`
    (default zero) with the number of refits that did not converge.
    `proportional_eiv_monte_carlo` names the simulated data set that could
    not be refitted.
16. The designs are factorised, not their information matrices: a
    Householder QR of the weighted, column-scaled basis rows gives the log
    determinant, the standardized variances and the trace of the inverse;
    the smallest eigenvalue comes from the singular values of the same
    matrix. `d_optimal_design` maps the candidate rows once into
    orthonormal coordinates, in which the D-optimal design is the same and
    the log determinant differs by a known constant, and iterates there.
    A log determinant is refused when the condition number of the scaled
    rows exceeds `1e14`; variances, the A, E and I criteria, certificates
    and `d_optimal_design` are refused above `1e10`; a matrix whose
    condition number times `p` times the machine epsilon reaches one is
    singular. No certificate is issued whose maximum is below the number
    of parameters. The test compares with rational arithmetic over offsets
    up to `1e6` and scales from `1e-6` to `1e6`: a log determinant that is
    returned is within `1e-3` of the exact one, and one must be returned
    for a line and a quadratic up to an offset of `1e6`, a cubic up to
    `1e4` and a quartic up to `1e3`, for eleven points with a span of ten.
17. `two_level_effects` refuses a row with an entry other than `-1` and
    `+1` and names it, as the docstring of the module restricts the
    function to coded two-level rows.
18. A term listed more than once, after canonicalisation, is refused.
19. A pseudo standard error of zero is refused with the reason: at least
    half of the contrasts used for it are zero. Docstring and code agree.
20. `foldover` checks its columns: integers inside the design.
21. `resolution` of a full factorial is `None` (its type is `int | None`)
    and its defining relation is `"I"`.
22. The columns are scaled by powers of two before the rank is taken;
    `rtol` must be finite and not negative.
23. `Factor.decode` and `encode` work with halves of the bounds. The tie
    tolerance of the randomization test is relative only.
24. `ExactDesign` refuses repeated support points and `efficient_rounding`
    pools the repeated points of an approximate design first.
    `exchange_exact_design` refuses basis vectors of unequal length with a
    `ValueError`.
25. `condensed` keeps a weight equal to the threshold.
26. An overflow of `polynomial_basis` is a `ValueError` that names the
    double range; a basis function that underflows is named in the
    refusal; a criterion that is not a string is a `TypeError`.
27. The fit is computed in the centred and scaled references
    `u = (x - mid) / half_range` and transformed back exactly, for the
    coefficients and for their covariance. A design whose condition number
    in these variables exceeds `1e10` is refused. The test compares with a
    least-squares solve in rational arithmetic for offsets up to `1e10`.
28. `converged` is true only when the reading is reproduced: each residual
    is within `1e-6` of the reading's standard deviation plus a rounding
    allowance. Otherwise `converged` is false and the new field `reason`
    of `QuadraticGainInverse` says why. The docstring states the rule and
    that the covariance of such a result is not valid.
29. Term indices must be integers; floats and strings are refused.
30. The axis is divided by its largest component before the norm is
    taken, so every finite non-zero axis gives the rotation about its
    direction. A non-finite axis or angle is refused.
31. Codes are counted from the readings: sorted, a new code begins where a
    reading lies more than half a step above the first reading of the
    current code. A spread that is not representable is refused.
32. `quantize` corrects the code against its own edges and saturates a
    clipped quantizer for a position that overflows; without clipping a
    reading whose code is not representable is refused. A support of more
    than `1 000 000` codes and a bin of zero width are refused. `fit_latent`
    refuses bounds that are reversed or not finite, naming `bounds`.
33. `inverse` checks `grid`, the coefficients and the range, and refuses a
    constant response by name.
34. The arguments are checked at entry.
35. The message names `step`. Distances are formed with `hypot` on scaled
    differences; a distance or a likelihood that is not representable is
    refused naming the argument.
36. The step and the allowance of the reproduction test are measured
    against a length of each reference: the larger of its magnitude and
    the standard error that the fit gives it. The result is the same in
    every unit of the references.
37. The change of the coefficients is measured against the larger of each
    coefficient's magnitude and its standard error from the expected
    information.

## Consequences

- Results that change for existing callers: the slope posterior with an
  informative prior; the D, A, E and I criteria, the designs and the
  certificates for points away from zero; the coefficients and covariance
  of `quadratic_gain_fit` away from zero; `distinct_codes`; the code of a
  reading within one rounding of a bin edge; the number of roots at a
  tangency; the titles of the Monte Carlo and mass-function figures.
- Refusals that are new: a design too ill-conditioned for a certificate
  (condition number above `1e10`, or `1e14` for the log determinant); a
  quadratic gain design with a condition number above `1e10` in centred
  variables; `two_level_effects` on rows with entries other than `-1` and
  `+1`, which includes designs with centre runs and definitive screening
  designs; duplicate terms; a zero pseudo standard error; repeated points
  of an `ExactDesign`; counts that are not integers; an oscillating
  refinement triple; a fitted distribution function outside `[0, 1]`; a
  zero efficiency gain; a code range above one million.
- Calls that returned a refusal and now return a result: densities that
  are infinite at a bound; mass functions on negative integers; the
  D-optimal design of a quadratic on `1e5 + i`; the quadratic gain fit at
  an offset of `1e6`; rescaled logistic, errors-in-variables and
  origin-line fits; a slope posterior
  whose prior lies away from the least-squares slope, for which an
  existing test had pinned the refusal.
- New fields: `GuentherPossoloMonteCarlo.unconverged_refits`,
  `QuadraticGainInverse.reason`. `FractionalFactorial.resolution` can be
  `None`.
- `exchange_exact_design` is about three times slower, since every trial
  design is factorised.
- Restrictions that are stated, not removed: effects are estimated for
  coded two-level rows only; `proportional_eiv_fit` fits positive slopes
  only; the two roots of `t^2 - 0.2 t + c_0` are one cluster when they are
  `1.9e-6` apart and two when they are `2.1e-6` apart, as the tolerance
  `1e-12 max|c|` at the critical point implies; a quantizer whose noise
  spans more than one million codes, a standard deviation above about
  `12 800` steps, is refused where it was enumerated.
- The accuracy of a log determinant falls with the conditioning: the error
  is `2e-6` for the quartic on `1000, ..., 1010` and `4e-4` on
  `3000, ..., 3010`. Beyond the limits the answer is a refusal, and a
  design whose condition number reaches `1 / (p eps)` is reported as
  singular although it may not be in exact arithmetic: the quartic on
  `10000, ..., 10010` gives `-inf` where the previous code gave `65.3`
  and the exact value is `21.218`. The D-optimal design of a quadratic on
  `3e5 + i` and `1e6 + i` is refused as too ill-conditioned to certify.
- Open observations, recorded in the progress document and not changed
  here: the order routine of `uq.verification` still returns an order for
  an oscillating triple, only the figure refuses it; gains of `1e295` and
  above draw with an overflow warning of matplotlib; for 100 refits of
  `guenther_possolo_monte_carlo` with 50 degrees of freedom and an
  uncertainty of `0.01`, 36 did not converge, which is now counted and
  whose tolerance was not examined; `origin_line_posterior`, the profile
  and bootstrap methods of the logistic fit and the errors-in-variables
  Monte Carlo were not made free of the unit of the data.
- The slope posterior loses accuracy when the repeat standard deviations
  approach the rounding of the readings, because the residual
  `y_i - b x_i` is formed from a rounded product: with repeat standard
  deviations of `2^-30` of the readings the posterior standard deviation
  was off by `7e-7`, relatively, at `2^-40` by `7e-4` and at `2^-48` by
  9 %. No refusal marks this range.
- Three changes of `origin_line_posterior` are told apart by no test and
  are not among the mutants: the scan without the prior standard
  deviation among its scales, the tail check removed, and the residual
  formed from the sum of the mode and the offset instead of from the two
  separately. No input was found on which they change a result; that has
  not been reviewed by a second person.

## Verification

"Before" is the code preceding this record and ADR-0499. Each test file
was run against both trees with the same command. Failed counts include
failed subtests; a subtest that passes is counted with the passed ones.
On the previous code the test that asks for a support of more than one
million codes was left out, since that code enumerates the support.

| Test file | Before | After |
|---|---|---|
| `tests/test_assurance_guard_foundation_plots.py` | 61 failed, 18 passed | 43 passed, 57 subtests |
| `tests/test_assurance_guard_calibration_models.py` | 121 failed, 26 passed | 43 passed, 153 subtests |
| `tests/test_assurance_guard_design_optimal.py` | 60 failed, 15 passed | 27 passed, 157 subtests |
| `tests/test_assurance_guard_design_two_level.py` | 41 failed, 21 passed | 26 passed, 57 subtests |
| `tests/test_assurance_guard_calibration_quadratic.py` | 115 failed, 21 passed | 23 passed, 159 subtests |
| `tests/test_assurance_guard_instruments.py` | 208 failed, 25 passed | 43 passed, 987 subtests |
| `tests/test_assurance_guard_local_approximation.py` | 25 failed, 9 passed | 12 passed, 37 subtests |

Other checks of the repaired tree:

- The seven files together pass on Python 3.11, 3.12 and 3.13:
  217 tests, 1607 subtests on each.
- Every `tests/test_assurance_*.py` file with the documentation contract,
  the documentation examples and the API reference test, on Python 3.12:
  3473 passed, 14284 subtests, none failed.
- 109 mutants of the repaired lines are registered in
  `tools/mutation_check.py` under the names `adr0500_*`; a run of
  `tools/mutation_check.py --only adr0500_` kills all 109.
- The 24 test files outside the assurance tests that name one of the
  sixteen modules of this record and of ADR-0499 pass:
  730 tests, 17 skipped, 295 subtests.
- `ruff check .` reports no finding; `mypy src/uncertis` reports no issue
  in 1058 source files.

Not verified here: the whole test suite on Windows and on Linux, which
is run before the record reaches the main branch, and branch coverage
of the repaired lines, which the next whole-suite coverage measurement
gives.

## References

- ADR-0481, ADR-0497, ADR-0498, ADR-0499.
- `docs/research/numerical-assurance-progress.md`.
