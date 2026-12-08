# ADR-0501: Routines whose answer changed with the unit or the origin of the data

- Status: Accepted
- Date: 2026-12-08

## Context

ADR-0499 and ADR-0500 record defects found by reading the source line by
line. This record covers what a mechanical screen found afterwards
(ADR-0502): every public function that takes numbers was called with its
data multiplied by powers of two from `2^-997` to `2^997` and moved by
powers of two up to `2^40`, and the result was compared with the one the
transformation requires. A multiplication by a power of two is exact, and
the test data are multiples of a small power of two, so the moved data are
exact as well; a result that does not follow is the routine's own.

Two kinds of defect came out. A routine that squares its data as given
fails outside magnitudes of about `1e-154` to `1e154`: it raises a bare
`OverflowError`, returns `inf` or zero, or reports data with spread as
constant. Such magnitudes are rare in practice, but the failure is silent
or misleading where it occurs, and for a ratio it has no reason to exist. A
routine that forms sums before it centres its data loses digits in
proportion to the square of the offset over the spread; this happens at
ordinary magnitudes, for time stamps, coordinates on a geographic grid,
frequencies near a carrier or temperatures in kelvin, and the result looks
like any other number.

Forty-six defects are recorded, in the order of the packages; the last
twelve were found on the repaired code, and the last two are not
repaired.

### Distributions

1. **A triangular law at a width far from one (P0).** `Triangular.pdf`, `cdf`,
   `sf` and `quantile` formed the product of two widths,
   `(upper - lower) (mode - lower)`, which underflows below a width of about
   `1e-154` and overflows above `1e154`. `Triangular(w, 2w, 4w).cdf(3w)`
   raised `ZeroDivisionError` at `w = 1e-200` and `OverflowError` at
   `w = 1e200`; the value is `5/6` at every width. A law built from quantile
   statements (`triangular_from_quantiles`) had the right end points and
   returned quantiles that were not the stated ones.
2. **The standard deviation of a law with a scale (P0).** `std` was
   `sqrt(variance)` for every family, so it failed wherever the variance
   left the range although the standard deviation did not:
   `Normal(0, 1e160).std` raised `OverflowError: (34, 'Result too large')`,
   `Normal(0, 1e-200).std` was `0.0`, and `Exponential(1e-200).std` raised
   `ZeroDivisionError`. The default skewness and kurtosis divided a central
   moment by a power of the variance and were `nan` or raised in the same
   places.
3. **Three single values (P0).** `Uniform(1e308, 1.5e308).mean` was `inf`
   (the sum of the bounds overflows; the mean is `1.25e308`).
   `LogNormal(-700, 30).variance` raised "lognormal variance exceeds float
   range" because one factor of the product overflows; the variance is
   `5.22e173`. A variance that is finite but beyond the largest double came
   back as a bare errno message for some families and as `inf` for others,
   and `inf` is also the value of a variance that does not exist.

### Descriptive statistics

4. **Quantile types 2 and 4 to 9 (P0).** ADR-0494 made the interpolation of
   type 7 finite for finite data; the other interpolating types kept
   `lower + fraction (upper - lower)` and type 2 kept `(lower + upper) / 2`.
   `quantile([-1e308, 1e308], 0.3, method=m)` was `inf` for `m` in 5, 8
   and 9, where the values are `-8e307`, `-9.33e307` and `-9e307`.
5. **Reliability variance when one weight dominates (P2).**
   `WeightedRunningMoments.variance(kind="reliability")` divides by
   `W - V / W` with `W` the sum of the weights and `V` the sum of their
   squares. With one observation of weight one and one of weight `1e-10`
   the difference keeps eight digits: the variance of the values `0` and
   `1` came back as `0.49999995857981794` where it is `1/2` for any two
   positive weights. At a weight of `1e-18` the difference is zero and the
   call was refused with "reliability variance denominator is not
   positive", which is false.

### Markov chain diagnostics

6. **Diagnostics of draws far from one (P2).** `split_rhat`,
   `effective_sample_size` and `monte_carlo_standard_error` squared the
   deviations of the draws as given. For four chains of two hundred standard
   normal draws multiplied by `1e-170` all three were `nan`; multiplied by
   `1e160` all three raised `OverflowError`. The first two are ratios and
   do not depend on the unit at all. `summarize_draws` and
   `MCMCResult.covariance` had the same fault.
7. **A Laplace approximation reported at a point that is not the mode (P0).**
   `laplace_approximation` takes the mode from `minimize_bfgs`, which stops
   on an absolute gradient norm. For a Gaussian of standard deviation `s`
   the gradient half a deviation from the mode is `0.5 / s`, below the
   tolerance for `s >= 1e8`. For the two-dimensional Gaussian centred at
   `(3s, -3s)` with deviations `(s, 2s)` and a start at the origin the
   result had `converged=True` with the mode `0.155` and `0.621` deviations
   away and the log normalizer off by `-0.205` at `s = 1e8`, and three and
   one and a half deviations away (the start itself) at `s = 1e12`.

### Descriptive statistics: moments, dependence, densities and robust means

8. **Skewness and excess kurtosis (P2).** The central moments were formed from
   the raw deviations. For forty lognormal values multiplied by `1e160`
   both raised `OverflowError: (34, 'Result too large')`; multiplied by
   `1e-170` both raised "undefined for zero variance", which is false. For
   the same values moved by `2^40` the skewness came back as `1.34243`
   where the exact value of the moved data is `1.34259`: the rounded mean
   leaves an error that enters the third moment in first order.
9. **Distance correlation (P0).** `distance_correlation` squared the distances
   as given. For two samples with a distance correlation of `0.6239` it
   returned `0.0`, the value for independent samples, when both were
   multiplied by `1e-200`, and raised "-inf + inf in fsum" at `1e200`.
10. **Bandwidth rules and selectors (P0).** The standard deviation behind
    `kde_bandwidth`, `oversmoothed_bandwidth` and the cross-validation
    selectors was the root of a variance of the raw data. At `1e-200` the
    bandwidth was `0.0`, so that `gaussian_kde` refused the sample as
    constant; at `1e200` the rules raised `OverflowError`.
11. **Multivariate kernel density (P2).** `gaussian_kde_multivariate` formed the
    covariance from the raw coordinates. Points multiplied by `2^520`
    failed with "-inf + inf in fsum"; multiplied by `2^-600`, or with
    one coordinate multiplied by `2^600`, they were refused as lying "in a
    lower-dimensional subspace", which they do not.
12. **Variance and covariance beyond the range (P2).** `variance` of data near
    `1e160` raised "OverflowError: math range error" and `covariance`
    raised "ValueError: -inf + inf in fsum"; neither names the quantity.
    `covariance` also failed with "intermediate overflow in fsum" for
    data multiplied by `2^510`, where the covariance is representable.
13. **Robust means (P0).** `catoni_mean` searched its root with an absolute
    tolerance of `1e-12` in the units of the data and formed the default
    variance bound from squared raw deviations. For data multiplied by
    `1e-20` it returned `0.1559e-20` where the estimate is `1.1556e-20`:
    the tolerance exceeds the data, and nothing in the result says so. At
    `1e-200` it raised "variance_bound must be positive" and at `1e200`
    `OverflowError`. `median_of_means` of six values of `1e308` in three
    blocks raised "intermediate overflow in fsum".

### Norms and rank correlation

14. **The Euclidean norm of three inverse-problem modules (P0).** The private
    `_norm` of `inverse.assimilation.fourdvar`,
    `inverse.gaussian.goal_oriented` and `inverse.linear.regularization`
    was `sqrt(fsum(v * v))`: the norm of `(3e200, 4e200)` was `inf` and
    that of `(3e-200, 4e-200)` was `0.0`. The norms feed stopping tests and
    reported residuals.
15. **Kendall's tau (P0).** `uq.modeling.fitting.kendall_tau` took the sign of
    the product of two differences. For data multiplied by `2^-600` every
    product underflows to zero, every pair was counted as a tie and tau was
    `0.0` where it is `0.7143`.

### A Bayesian straight line

16. **`straight_line_posterior` away from the origin (P2).** The residuals were
    `y - intercept - slope x`, in which the intercept, of the size of the
    offset times the slope, cancels against `slope x`. With the abscissae
    moved by `2^30` the variance of the slope changed in the seventh digit
    (`0.0018325615` for `0.0018325621`) and at `2^40` in the fourth
    (`0.0018330`). The slope itself was right.

### Surrogates and solution verification

17. **Observed order of accuracy (P0).** `observed_order_of_accuracy(-1e308,
    1e308, 1.5e308)` returned `inf`: the difference of the first two values
    overflows although the order, `log2(2e308 / 5e307) = 2`, is an ordinary
    number.
18. **Sparse distillation (P2).** `distill_sparse_regression` with targets
    multiplied by `1e300` raised a bare `OverflowError`; inputs multiplied
    by `1e160` did the same from a monomial and inputs multiplied by
    `1e-160` raised "-inf + inf in fsum".
19. **Gaussian-process regression and the unit of the outputs (P2).**
    `fit_gaussian_process` standardized the values with a variance of the
    raw values: outputs multiplied by `1e155` or more raised
    `OverflowError`, and outputs multiplied by `1e-300` were refused as
    "constant; nothing to regress". `predict_with_variance` squared the
    output scale in the same way.
20. **Warped Gaussian process (P2).** `fit_warped_gp` refused positive outputs
    multiplied by `1e150` or `1e-150` as constant.
21. **Bayesian Gaussian process and the spread of the inputs (P1).**
    `fit_bayesian_gp` with inputs multiplied by `1e6`, `1e-6` or `1e200`
    failed with "initial point must have a finite log-density": the default prior
    centres the log length scale on the spread of the inputs, and the
    sampler starts there although the prior has no mass beyond twelve units
    of the logarithm. The message names neither the inputs nor the limit.
22. **A negative index of an EDMD eigenpair (P3).** `EDMDResult.eigenfunction`
    with the index `-1` returned the last eigenfunction, where the
    Karhunen-Loeve model of `stats.processes`, the other indexed accessor
    of this kind, raises `IndexError` outside `0 <= index < count`.

### Calibration and monitoring

23. **Matrix gain fit away from the origin (P0).** `matrix_gain_fit` built the
    Gram matrix of `(x, 1)` from the raw data and removed the mean
    afterwards. For twelve readings on a line of gain `0.7510003528`, with
    abscissae of magnitude at most four, the fitted gain was `0.7509460`
    when both variables were moved by `2^20`, `0.75` at `2^26` and `0.0` at
    `2^30`; at `2^40` the call was refused with "the reference vectors do
    not span the design". With both variables multiplied by `2^-531` the
    gain was `inf`.
24. **Area of a polygon away from the origin (P0).** `polygon_area` summed the
    shoelace products of the raw coordinates. The area of a rectangle of
    sides three and two was `0.0` when it was moved by `2^30` in both
    coordinates, and `inf` when the coordinates were multiplied by `1e200`.
25. **AR(1) baseline fit (P2).** `fit_ar1` took the observed information by
    central differences around a mean rounded in the units of the record.
    For a record of forty values of order one the standard error of the
    mean, `0.17326184`, came back as `0.17326228` at an offset of `2^20`
    and `0.1733883` at `2^30`; at `2^40` the fit failed with "matrix must
    be positive definite", and for a record multiplied by `2^-332` with
    `ZeroDivisionError`.

### Agreement, sequential and robust statistics of `measurement`

26. **Pearson correlation far from unit scale (P0).**
    `measurement.comparison.agreement.pearson_correlation` and
    `measurement.data.quality.pairwise_correlation` formed the squares and
    products of the deviations unscaled. For two samples with a
    correlation of `0.2838` the result was `0.0` when both were multiplied
    by `2^332`, `ZeroDivisionError` at `2^-332` and "-inf + inf in fsum" at
    `2^1000`.
27. **Concordance and Bland-Altman statistics (P2).** `concordance_correlation`
    and `bland_altman` centred the readings on rounded means and took the
    mean difference as a difference of two rounded means. A common offset
    of `2^40` cost about seven digits of the concordance
    (`0.07166455789` for `0.07166455800`); readings multiplied by `2^1000`
    raised `OverflowError`, and readings multiplied by `2^-531` were
    refused as "the same constant" or "the same level".
28. **Normal-mean confidence sequences away from the origin (P0).**
    `gaussian_t_confidence_sequence` kept running sums of the readings and
    of their squares and formed the variance as their difference. For
    thirty readings of spread four, whose last interval is
    `(-1.76409, 1.11682)`, the interval was `(-1.76407, 1.11680)` when the
    readings were moved by `2^20`, and at `2^30` and `2^40` it had zero
    width at `-0.3236` from the offset: an anytime-valid interval that
    excludes every value but one. The t log e-process, the universal
    sequence and the predictable estimates of
    `design.universal_inference.normal_mean` summed unscaled squares; the
    log e-process was `nan` for readings multiplied by `2^531`.
29. **Huber location away from the origin (P2).** `huber_location` took the
    median of the raw values, and the mean of the two middle values is
    rounded at a large offset. The standard error `0.29260440` came back
    as `0.29260744` at an offset of `2^40`, and the iteration stopped
    after three steps where it takes nine.

### Regression, smoothing and incomplete data of `stats.inference`

30. **Linear models whose columns lie far from zero (P0).**
    `variance_inflation_factors` regressed raw columns on raw columns. For
    two predictors of spread four with a factor of `1.328873706` the
    result was `1.32887374` when both columns were moved by `2^30` and
    `inf`, the mark of an exact linear dependence, at `2^40`; a column
    multiplied by `2^-664` raised `ZeroDivisionError`. `fit_linear_model`
    with an intercept lost the same digits: the standard error of a slope,
    `0.05544629348`, was `0.05544628073` at `2^30`, and at `2^40` the fit
    was refused with `RankDeficientDesignError`, naming two columns that
    are not dependent.
31. **Kernel regression and LOESS (P2).** The local-linear sums, the bandwidth
    rule and the robustness cut-off of `kernel_regression` and `loess` used
    the raw abscissae and responses, so that the cross-validation curve,
    the selected bandwidth and the residuals changed with a common offset.
32. **Penalized and smoothing splines (P2).** `fit_pspline` and
    `fit_smoothing_spline` built the B-spline basis, the response and the
    Reinsch system in the raw coordinates and units, with the same
    dependence on the origin and on the unit of either variable.
33. **Normal fit of incomplete data (P2).** `fit_incomplete_multivariate_normal`
    ran the EM iteration and the information matrix on the raw data: the
    estimates and their standard errors changed with the origin of a
    variable, a variable of magnitude `2^531` raised a bare
    `OverflowError`, and one of magnitude `2^-664` was reported as having
    no variation. `impute_multivariate_normal` shared the arithmetic.
34. **Effect sizes and the Durbin-Watson statistic (P2).**
    `pooled_standard_deviation`, `cohens_d`, `hedges_g` and `durbin_watson`
    summed unscaled squares. For data multiplied by `2^-600` `cohens_d`
    raised "pooled standard deviation is zero" and `durbin_watson` "the
    residuals are all zero"; at `2^600` both raised `OverflowError`. Both
    statistics are ratios and do not depend on the unit.

### Found on the repaired code

35. **Modal assurance criterion (P0).** `inverse.identification.modal.mac`
    formed `(a'b)^2 / ((a'a)(b'b))` from the shapes as given. The products
    are of the fourth degree, so they overflow for components above about
    `1e77` and lose their bits below about `1e-77`. For the shapes
    `(1, 2, 3)` and `(3, 1, 2)`, whose criterion is `121/196 = 0.6173`,
    the function raised `OverflowError` when both were multiplied by
    `2^256`, returned `0.6667` at `2^-270`, raised `ZeroDivisionError` at
    `2^-332`, and returned `1.0` at `2^531`: the quotient of two
    infinities is not a number, and `min(1.0, nan)` is `1.0`. The two
    wrong values came without an error.
36. **Inverse prediction from a matrix gain fit away from the origin (P0).**
    `matrix_gain_inverse_prediction` propagated the covariance of the gain
    and of the offset at zero through a Jacobian of the size of the
    reference values. The two estimates are the more nearly dependent the
    farther the references lie from zero, and the result is a difference
    of large numbers. For twelve readings on a line of gain `0.7` and a
    reading of `0.5` with variance `0.01`, the variance of the reference
    value is `0.035682820`. With the references moved by `2^30` it was
    `225.1` on the code before this record and `-0.344`, a negative
    variance, once the fit of item 23 was repaired; at `2^40` it was
    `2.3e22` and `384190`. This was found by calling the function on the
    repaired fit; the screen does not call it.
37. **Concordance interval at an extreme unit (P2).**
    `measurement.comparison.proficiency.concordance_interval` formed the
    second moments of the two samples in the unit of the readings. The
    coefficient is a ratio and has no unit. For two samples of sixty
    readings with a coefficient of `0.9423`, both multiplied by one power
    of two, it raised "the interval needs a positive Pearson correlation"
    at `2^332`, `OverflowError` at `2^531`, `ZeroDivisionError` at
    `2^-332` and "a constant sample has no concordance interval" at
    `2^-997`.
38. **Dispersion ellipse at an extreme unit (P2).**
    `engineering.aerospace.ascent.dispersion_ellipse` formed the variances
    and their determinant in the unit of the data: `OverflowError` from
    `2^332` and "sample covariance is singular" from `2^-332` for a sample
    with spread.
39. **L-moments of data far from zero (P2).**
    `engineering.risk.hazard.extremes.sample_l_moments` formed the
    probability-weighted moments from the data as given, and the weights
    amplify the rounding of the offset. For sixty observations with
    L-moments `(2.05516, 0.85876, 0.51256)` of orders two to four, an
    offset of `2^30` changed the second in its eighth digit and an offset
    of `2^40` gave `(2.05518, 0.85889, 0.51221)`. The loss is in
    proportion to the offset, not to its square.
40. **Mean residual life at an extreme unit (P0).**
    `engineering.risk.hazard.extremes.mean_residual_life` squared the
    excesses in the unit of the data. It raised `OverflowError` at
    `2^531`. At `2^-531` a confidence limit was wrong in its seventh
    digit, and at `2^-664` in its first: `5.03e-200` where the limit is
    `3.95e-200`. The limits came without an error.
41. **Robust location of data far from zero (P1).**
    `stats.inference.regression.robust.robust_location` ran its iteration
    on the data as given and stopped on a step below `tolerance` times
    the scale. At an offset of `2^20` neighbouring doubles are farther
    apart than that, and for one sample of the screen the iteration ran
    to its limit of 500 and reported `converged=False` with a correct
    estimate. At larger offsets it stopped early: for sixty observations
    it made five iterations at `2^40` where it makes fourteen at zero,
    and the standard error was `0.3350979` where it is `0.3351005`.
42. **Common-mean fit away from the unit scale and the origin (P2).**
    `measurement.inference.imputation_stacked_lr.fit_common_mean` formed
    its moments in the unit of the data and about its origin. It raised "sample covariance is not positive definite"
    at `2^332`, "-inf + inf in fsum" at `2^531` and `ZeroDivisionError` at
    `2^-332`. With the data moved by `2^40` an entry of the restricted
    covariance was `5.1266072` where it is `5.1265994`, a loss in
    proportion to the offset.
43. **Inverse prediction from a straight line whose references lie far
    from zero (P0).** `measurement.calibration.inverse_prediction`
    takes the slope, the intercept at zero and their covariance, and
    propagates them through a gradient of the size of the reference
    values, as the function of item 36 did. For twelve references
    `0, 1, ..., 11` and readings on a line of slope `0.7`, `ols_line`
    followed by `inverse_prediction` for a reading of `3.5` with standard
    uncertainty `0.1` gives a standard uncertainty of `0.145724`. With
    the references moved by `2^20` the result agrees to seven digits; at
    `2^26` it is low by one part in a thousand, at `2^30` it is
    `0.101808`, and at `2^40` it is low by eight parts in a thousand. No
    error is raised, and the code before this record returns the same
    values. The three numbers that the function is given cannot carry
    the answer once the references are far from zero. The screen does
    not call the function, because it takes coefficients and not a
    sample; the case was found by repeating the check of item 36 on the
    straight-line fit.
    `holdout_check` calls the function with the coefficients of its
    fit, and so does the inference of an `ExperimentCampaign`, whose
    calibrate event stores the coefficients at zero and whose line is
    rebuilt from them. For a campaign of twelve records at the levels
    `1, 2, 3, 4`, with data that are exact doubles at every offset,
    the inferred standard uncertainty was high by `9.0e-6` with the
    levels moved by `2^20`, high by `3.4e-3` at `2^26`, exactly zero
    at `2^30` for an indication known to `0.1`, and low by `2.9` per
    cent at `2^40`; the validation of the held-out level was refused
    at `2^30` because its combined uncertainty was zero.
    `multichannel_inverse_prediction` and
    `correlated_standards_study` call it with coefficients at zero of
    their own: for two channels on the same references the first
    returned a standard uncertainty high by `5.6e-4` at `2^26`, and the
    second, with a shared standard error, one that is `1.50` times the
    unmoved one at `2^30`.
44. **Inverse prediction of the quadratic gain model away from zero
    (P0).** `quadratic_gain_inverse_prediction` started its iteration
    from the linear inverse of the gain and the offset, which is the
    tangent of the fitted model at zero. For twelve references
    `0, 1, ..., 10, 12`, readings near `1.5 + 0.9 x + 0.02 x^2` and a new
    reading of `7.0` the estimate is `5.44871` with standard uncertainty
    `0.013009`; the vertex of the fitted parabola is at `-24.3`. With the
    references moved by `8`, `16` or `24` the estimate moves with them.
    Moved by `32`, by `273.15` or by `1000`, the default call returned the
    other root of the parabola, `54.07` below the offset and outside the
    range of the references, with a standard uncertainty of `1.894` and
    `converged=True`: zero is then on the far side of the vertex, and the
    tangent there points away from the references. Given a start near
    the references the call returned the right root at `2^10`. Farther
    out, with such a start, it raised a bare
    `ValueError: math domain error` from `2^16` to `2^26`, and at `2^30`
    it returned an estimate off by `2.5` and a standard uncertainty
    `9.6e8` times the unmoved one, with `converged=True`. A full
    quadratic in `x` is a full quadratic in `x - c`, so the estimate has
    to move with the references and its uncertainty must not change.
    Found by repeating the check of item 43 on the other inverse
    predictions.
45. **Cubic gain fit away from zero (P1, open).** `cubic_gain_fit` with
    one cubic and one quadratic term fits the twelve references at zero
    and moved by `2^5`. Moved by `2^10` and beyond it raises `the
    reference vectors do not span the design`, with a pivot of the size
    of the rounding error against a rank threshold of `1e-12`, although
    the design has the same rank at every offset.
46. **Joint inverse prediction from several channels far from zero (P2,
    open).** `joint_inverse_prediction` propagates the coefficients at
    zero of the multichannel fit through a gradient of its own. For two
    channels on the twelve references its standard uncertainty is the
    unmoved one to `1.3e-7` at `2^20`, high by `6.5e-6` at `2^23` and low
    by `1.9e-5` at `2^26`, without an error; at `2^30` the fit is
    refused.

## Decision

### Distributions

1. `Triangular` forms the two ratios `(x - lower) / (upper - lower)` and
   `(x - lower) / (mode - lower)` and multiplies them; the quantile is
   `lower + (upper - lower) sqrt(p (mode - lower) / (upper - lower))` and
   its mirror image above the mode. No product of two widths is formed.
2. Every family with a location, a scale or a rate has a closed form of
   `std` that does not pass through the square: the continuous families
   Normal, Uniform, Laplace, Logistic, Student t, Exponential, Gamma,
   chi-square, F, Weibull, lognormal, Pareto, Rayleigh, Gumbel, generalized
   extreme value, generalized Pareto, Triangular, PERT, truncated normal and
   the affine transform of a law, and the discrete families geometric,
   negative binomial and discrete uniform. The default, `sqrt(variance)`,
   remains for the laws without such a form: mixture, empirical, truncated
   and maximum-entropy. The default skewness and kurtosis integrate powers
   of the standardized point `(x - mean) / std`, so no power of the scale is
   formed.
3. One rule for a variance that the doubles cannot hold. A variance that
   does not exist as a finite number (Pareto with a shape of two or less,
   Student t with two or fewer degrees of freedom) is `inf`; an undefined
   one is `nan`; a variance that is finite and larger than the largest
   double raises `OverflowError` with the message
   "<Family> variance exceeds float range"; one below the smallest double is
   returned rounded, and the docstring of `variance` says so. `std` is then
   still exact. `Uniform.mean` halves the bounds when their sum overflows,
   and the lognormal variance is judged as a product, not factor by factor.

### Descriptive statistics

4. The interpolation of type 7, which uses the half-span twice when the span
   overflows, serves types 4 to 9; type 2 averages by the plain sum when it
   is finite and by the halves when it is not. Where nothing overflows the
   expressions are the previous ones.
5. `WeightedRunningMoments` accumulates the pair sum
   `P = sum_{i<j} w_i w_j`, a sum of positive terms, so that
   `W - V / W = 2 P / W` without a subtraction. The reliability denominator
   is `2 P / W` where the subtraction would cancel (`2 P < 1e-3 W^2`) and
   the previous expression elsewhere, so the variance of weights of
   comparable size keeps its bits. The call is refused only when the
   denominator is truly zero: one observation, or all the weight on one.
   The saved state carries the pair sum as an optional field,
   `scaled_pair_weight`, written when it cannot be derived accurately from
   the two totals; a state without it loads as before.

### Markov chain diagnostics

6. The draws are divided by a power of two near their largest magnitude,
   which is exact, and centred on the chain means; the exponent is carried
   to the end. `split_rhat`, `rank_normalized_rhat` and the effective sample
   sizes are free of the unit. `monte_carlo_standard_error`, the standard
   deviation and mean of `summarize_draws`, and `MCMCResult.mean` and
   `covariance` are scaled back, and a result that is beyond the range is
   refused with a `ValueError` that says whether it overflows or underflows.
7. `laplace_approximation` checks the point that BFGS gives. The Newton
   decrement `g' H^-1 g` there, with `H` the Hessian that the approximation
   needs anyway, is free of the unit of the parameters. If it exceeds
   `1e-10`, damped Newton steps (at most 50) finish the search, and
   `converged` is true only if the decrement at the returned point is at
   most `1e-10`. A target on which no step is admissible keeps the point and
   has `converged=False`. The stopping rule of `minimize_bfgs` itself is not
   changed; it is the open decision of ADR-0494, items 8 and 9.
### Descriptive statistics: moments, dependence, densities and robust means

8. `skewness` and `excess_kurtosis` form the moments from deviations from
   the refined mean, divided by a power of two, with the mean of those
   deviations removed once more. Zero variance is reported only when all
   values are equal.
9. `distance_correlation` scales the observations by one power of two and
   the distances by a second, both exact, and scales the covariance and
   the variances back. A covariance or variance beyond the largest double
   is refused with a `ValueError` that names it.
10. The bandwidth rules use the scaled standard deviation; the
    cross-validation criteria and selectors work on the sample multiplied
    by a power of two and scale their results back. The product with the
    sample-size factor is formed before the standard deviation is
    multiplied in. A bandwidth beyond the largest double is refused by
    name.
11. `gaussian_kde_multivariate` divides every coordinate by a power of two
    near its range before the covariance is formed, and the density, the
    likelihood, the draws and the covariance matrices carry the exponents.
    `MultivariateKernelDensity` holds them in a private field with a
    default of no scaling, so that the class is still built from the seven
    fields it had. `pdf` raises a named `OverflowError` where the density
    exceeds the largest double; `log_pdf` stays finite and is `-inf` for a
    point whose density is below the range.
12. `covariance` scales the deviations before forming the products, as
    `variance` does. A variance or standard deviation above the largest
    double raises `OverflowError` and a covariance above it `ValueError`,
    each naming the quantity; a result below the smallest double is
    returned rounded.
13. `catoni_mean` searches its root for the observations measured from the
    sample minimum and divided by a power of two near the range. The
    default of `tolerance` is `None`, which means `1e-12` times the sample
    range; a number given by the caller is absolute, in the units of the
    data, as before. A plug-in bound or default scale beyond the double
    range is refused by name. `median_of_means` uses the overflow-safe mean
    for its blocks and for the two middle block means.

### Norms and rank correlation

14. `core._dense.euclidean_norm` returns `sqrt(fsum(v * v))` when that sum
    lies between `2^-960` and the largest double, so that the result at
    ordinary magnitudes is the one it was, and otherwise divides the vector
    by a power of two near its largest entry first. The three modules call
    it.
15. `kendall_tau` compares the signs of the two differences and does not
    form their product.

### A Bayesian straight line

16. `straight_line_posterior` forms the residuals as
    `(y - ybar) - slope (x - xbar)`.

### Surrogates and solution verification

17. `observed_order_of_accuracy` uses the plain differences when both are
    finite and otherwise scales the three values by one power of two; when
    the ratio of the differences leaves the range it takes the difference
    of their logarithms. The docstring says that the signs of the
    differences are not examined.
18. `distill_sparse_regression` divides the targets and the threshold by
    one power of two and scales the coefficients and the misfit back. A
    monomial that overflows, and a fitted coefficient that is not a finite
    double, raise a `ValueError` that says to rescale the inputs to order
    one. The threshold remains in the units of the targets.
19. `fit_gaussian_process` rescales the values by one power of two before
    the mean and the standard deviation are formed. The log marginal
    likelihood changes by `-n log s` under a scale `s` of the outputs, as
    the density does. `predict_with_standard_deviation` is added, because
    the variance of a prediction is not a double for outputs above about
    `1e154`; there `predict_with_variance` returns `inf`, and `0.0` where
    it underflows. An input whose spread is outside
    `[2 e^-25, 2 e^25]` is refused before the optimisation, with the
    spread and the range in the message.
20. `fit_warped_gp` divides the outputs by the power of two nearest their
    geometric mean before the Box-Cox warp and holds the exponent in the
    field `scale_exponent` (default `0`). `log_likelihood` remains the
    density of the outputs as given. `quantile` and `median` are in the
    units of the outputs; `predict_latent` is in the warped units of
    `y / 2^scale_exponent`.
21. `fit_bayesian_gp` checks before sampling that the start lies in the
    support of the prior. With the default prior the refusal names the
    input, its spread and the supported interval `[4 e^-12, 4 e^12]`,
    about `2.5e-5` to `6.5e5`. The prior is not changed.
22. `EDMDResult.eigenfunction` raises `IndexError` outside
    `0 <= index < count`.

### Calibration and monitoring

23. `matrix_gain_fit` centres every column of `x` and `y` on its
    compensated mean, divides it by a power of two, fits the deviations and
    rebuilds the offset, the inverse of the design, the covariance and the
    error covariance in the units of the data. A result that is not a
    finite double is refused as "not representable"; the entries of
    `design_inverse` alone may be infinite.
24. `polygon_area` forms the shoelace sum from the vertices measured from
    the first vertex and divided by a power of two. A span or an area
    beyond the range is refused as "not representable".
25. `fit_ar1` centres the record, divides it by a power of two, and runs
    the search, the information matrix and the log-likelihood on that
    record; the mean, the variance and the standard errors are scaled
    back and the log-likelihood is shifted by the logarithm of the scale
    for each observation. A variance or standard error that is infinite or
    zero in the units of the data is refused.

### Agreement, sequential and robust statistics of `measurement`

26. One private helper forms the correlation from deviations about the
    refined means, divided by a power of two near their largest, with the
    corrected cross sum; both functions use it. A constant sample is still
    refused, or `nan` in the pairwise matrix.
27. `concordance_correlation` takes the bias as the refined mean of the
    paired differences and uses one power-of-two scale that includes the
    exponent of the bias. `bland_altman` forms the differences first and
    the trend from scaled deviations about refined centres. A difference,
    spread, slope or slope error that is not a finite double is refused
    with its reason.
28. The Gaussian sequence updates the mean and the variance from
    deviations about the first reading, divided by a power of two; a radius
    beyond the range is `inf`. The t log e-process uses scaled deviations.
    The universal sequence and the predictable estimates keep the mean as
    its distance from the prior mean and the sum of squares about the
    first reading; sums beyond the range are refused with a `ValueError`
    that names the cause.
29. `huber_location` works on the values measured from the lower median,
    which is exact for values near one another, and adds the reference back
    to the final estimate only. The scale, the weights, the standard error
    and the number of iterations no longer depend on the offset.

### Regression, smoothing and incomplete data of `stats.inference`

30. `variance_inflation_factors` centres every column on its mean, scales
    it by a power of two and regresses centred columns on centred columns;
    a single predictor has the factor one, and `inf` is returned only for a
    column that is dependent to the rank tolerance. `fit_linear_model`
    centres a column on its mean when the design has a constant column and
    the mean is larger in magnitude than the range of the column, factors
    that design, and maps the coefficient of the constant column and its
    row and column of `(X'X)^-1` back. The differences are exact, and a
    design whose columns lie near zero is factored as given, so that such
    a fit is bit for bit the previous one.
31. `kernel_regression` and `loess` work on centred and scaled responses
    and abscissae, with a bandwidth rule that depends on neither, and scale
    the score, the fitted values and the residuals back.
32. The splines are fitted in centred and scaled coordinates. The REML
    criterion is shifted and the GCV criterion scaled by the exponent of
    the response; coefficients, covariance and fitted values are scaled
    back, and a result outside the range is refused as not representable.
    A refusal for a point outside the domain names the coordinate of the
    data.
33. The incomplete-data fit centres a variable whose mean exceeds its range
    and scales one whose magnitude is outside `2^-100` to `2^100`, runs EM
    on those data, maps the mean, the covariance and the standard errors
    back and subtracts the Jacobian from the log-likelihood. Start values
    are mapped into the working coordinates. `impute_multivariate_normal`
    refuses a variable outside the window with a `ValueError` that names
    its scale.
34. The effect sizes scale the samples, and the null value, by a power of
    two when their magnitude is outside `2^-100` to `2^100`; the pooled
    deviation is scaled back, or refused as not representable.
    `durbin_watson` scales the residuals in the same way.

### Found on the repaired code

35. `mac` divides each shape by the power of two above its largest
    component before the products are formed. The division is exact, so
    the criterion at ordinary magnitudes is unchanged, and the value is
    the same for every unit of either shape.
36. `MatrixGainFit` carries the centre of the reference values, the
    offset of the line at that centre as a pair of doubles (a value and
    the rounding error of its sum), and the covariance of the gain and of
    that offset. `matrix_gain_fit` fills them.
    `matrix_gain_inverse_prediction` uses them when they are present: it
    solves for the reference value relative to the centre, propagates the
    centred covariance, and adds the centre at the end. A fit without
    them is treated as before. `parameter_jacobian` is still reported for
    the gain and the offset at zero.
37. `concordance_interval` divides both samples by one power of two taken
    from the largest reading of either. The division is exact and the
    results at ordinary magnitudes are the same bits.
38. `dispersion_ellipse` divides the sample by one power of two and
    scales the centre and the semi-axes back. A semi-axis that is not a
    finite positive double raises `ValueError` and names it.
39. `sample_l_moments` forms the moments of orders two and above from the
    deviations from the middle order statistic. The first is the mean of
    the data as given, the same bits as before; the others agree with the
    previous ones to rounding at ordinary magnitudes and no longer move
    with an offset.
40. `mean_residual_life` divides the excesses by a power of two before
    they are squared and scales the limits back. An excess or a limit
    that is not a finite double raises `ValueError` and names it.
41. `robust_location` subtracts the middle order statistic, iterates on
    the differences and adds it to the estimate and to the interval. The
    scale, the weights, the standard error, the number of iterations and
    the flag are the same at every offset of the tests.
42. `fit_common_mean` divides the rows by a power of two and forms the
    moments about the first row. A mean is kept as that row plus a small
    difference, so that a difference of means is formed from small
    numbers. Both log-likelihoods carry the term of the unit in the log
    determinant. A covariance that is not a finite double in the unit of
    the data raises `ValueError` and names it; for data of unit spread
    that is the case from about `2^511`.
43. `StraightLineFit` carries three further fields: `centre`, an
    abscissa near the references; `centred_intercept`, the value of the
    line there; and `centred_covariance`, the covariance of the slope
    and of that value. `ols_line` and `york_line` form them from the
    centred sums they already hold, and `deming_line`, which gives no
    covariance, fills the first two. `inverse_prediction` takes the
    keyword `centre`, the abscissa at which its intercept and covariance
    are given; with the default of zero every result is the previous one
    bit for bit. Through the centred fields the uncertainty of the
    example is the exact one to `7.6e-17` at every offset up to `2^50`,
    and the estimate lies within the spacing of doubles there. A call
    whose coefficient terms cancel to less than `2^-40` of the sum of
    their magnitudes is refused with a message that names the keyword,
    because forty of the fifty-three bits are then lost; the test is on
    a ratio and does not depend on the unit of either axis. For the
    example the plain call is answered at `2^20`, with a relative error
    of `1.8e-7`, and refused from `2^22`. The new method
    `StraightLineFit.inverse_prediction(z, u_z)` uses the coefficients
    at zero while they pass that test, so that its results near zero are
    those of the plain call bit for bit, and the centred fields when the
    plain call is refused; `holdout_check` calls it. The calibrate
    event of a campaign stores `centre`, `centred_intercept` and
    `centred_covariance` with the line, the line rebuilt from the
    event holds them, and the inference of a campaign goes through
    the method. The schema version of the record is unchanged: a
    reader of the previous form ignores the three keys, and a record
    without them is read as before, its inference far from zero
    refused. For the campaign of the context the inferred value and
    its uncertainty, and the prediction, uncertainty and normalized
    error of the held-out level, are those of rational arithmetic to
    a relative `1e-9` at every offset up to `2^30`. At `2^40` the
    uncertainty is low by `2.7e-6`: the value of the line at the
    centre is of the size of the indications and is rounded to their
    spacing, `2^-11` there, which is a loss in proportion to the
    offset and not to its square. Between the two forms of the
    repair, with the plain call refused and the campaign unchanged,
    the inference and the validation of the campaign were refused
    from `2^20`.
    `multichannel_inverse_prediction` and `correlated_standards_study`
    hold no centred description: for the examples of the context they
    are refused from `2^26`, where they returned a wrong value, and the
    message names fields that their fits do not have.
44. `QuadraticGainFit` carries three further fields: `centre`, the
    mid-range of the references; `centred`, the same model written in
    `x - centre`, with its coefficients, covariance and design inverse
    taken from the frame in which the fit is computed and not from the
    covariance about zero; and `centred_source`, the gain, quadratic
    coefficients, offset and covariance that the fit returned with it.
    Without a `start`, the iteration begins with one Gauss-Newton step
    taken at the centre, which lies among the references whatever
    their offset. The iteration, its step and residual tests and the
    covariance are formed in `x - centre`, and the centre is added to
    the estimate at the end. For the example the default call returns
    the root among the references at every offset from `8` to `2^30`,
    and the tests compare the covariance with exact rational
    arithmetic to a relative `1e-12` and the estimate to the spacing
    of doubles at offsets up to `2^40`. The centred model stands for
    the fit only while the fit holds exactly the values of
    `centred_source`: a fit in which a coefficient or the covariance
    was replaced, and a fit built by hand, are handled about zero as
    before. A first form of the repair compared the two models to
    `1e-8` of the size of their terms instead; at an offset of `2^20`
    it ignored a gain replaced by one part in `1e9`, which moved the
    estimate by `26`, and a replaced covariance at any offset. Only one
    channel, one input and the term `(0, 0)` were tested with moved
    references.
45. Not repaired by this record. The fit has to form its design about
    the centre of the references, as `quadratic_gain_fit` does. The
    finding is open in the ledger and counts against the release rule.
46. Not repaired by this record. The remedy is that of item 43 for the
    fit of several channels. The finding is open in the ledger.

## Consequences

Results at ordinary magnitudes and near the origin are the previous ones
except where a table below says otherwise; the repairs act where a result
was lost. Changes that a caller can see:

- **Refusals with a name.** Where a result cannot be a double, the bare
  `OverflowError`, `ZeroDivisionError` or "-inf + inf in fsum" is replaced
  by an error that names the quantity. A finite variance of a distribution
  beyond the largest double raises `OverflowError` with
  "<Family> variance exceeds float range", where some families returned
  `inf`; `inf` now means only that the variance does not exist. `variance`
  and `standard_deviation` of data raise `OverflowError`, `covariance`
  and the other routines of this record raise `ValueError`.
- **`laplace_approximation` can report `converged=False`** where it
  reported `True`: the flag is true only if the Newton decrement at the
  returned point is at most `1e-10`.
- **`catoni_mean`.** The default of `tolerance` changed from `1e-12`, in
  the units of the data, to `None`, which is `1e-12` times the sample
  range. A call that passes a number behaves as before; a call that
  relies on the default returns an estimate that differs within the old
  tolerance (in the thirteenth digit for the sample of the tests) and no
  longer depends on the unit. The signature snapshot records the change.
- **Dataclass fields with defaults.** `MultivariateKernelDensity` has the
  private field `_shifts`, `WarpedGPRegression` the field
  `scale_exponent`, `MatrixGainFit` the fields `centre`,
  `centred_offset`, `centred_offset_error` and `centred_covariance`,
  `StraightLineFit` the fields `centre`, `centred_intercept` and
  `centred_covariance`, `QuadraticGainFit` the fields `centre`,
  `centred` and `centred_source`, and
  the saved state of `WeightedRunningMoments` the optional entry
  `scaled_pair_weight`. Each has a default that means the previous
  behaviour, so earlier constructions and saved states load.
- **Warped Gaussian process.** `predict_latent` is in the warped units of
  `y / 2^scale_exponent`; for outputs whose geometric mean lies between
  about `0.71` and `1.41` the exponent is zero and nothing changes.
- **Gaussian process.** `predict_with_variance` returns `inf`, or `0.0`,
  where the variance is not a double; it raised before.
  `predict_with_standard_deviation` is new. The log marginal likelihood is
  the density of the outputs as given, as it was at ordinary magnitudes.
- **New refusals of inputs.** `fit_gaussian_process` refuses an input whose
  spread is outside about `2.8e-11` to `1.4e11`, and `fit_bayesian_gp`
  with the default prior one outside about `2.5e-5` to `6.5e5`; both failed
  before, later and without naming the input. The second interval is
  narrow enough to meet in practice (a pressure in pascal, a frequency in
  hertz); the inputs have to be rescaled, or a prior given.
- **Inverse prediction from a straight line.** `inverse_prediction` has
  the keyword `centre`, and `StraightLineFit.inverse_prediction` is new.
  The plain call with coefficients at zero is refused where its terms
  cancel beyond forty bits; for references whose distance from zero is
  more than a few million times their spread it returned a wrong
  uncertainty before. Between the origin and that refusal it loses
  digits in proportion to the offset, as before. `holdout_check` and
  the inference and validation of a campaign are answered about the
  centre there; `multichannel_inverse_prediction`,
  `correlated_standards_study` and any caller that passes coefficients
  at zero are refused, and have to subtract a constant near the
  references before fitting.
- **Inverse prediction of the quadratic gain model.** Without a `start`
  the iteration begins at the centre of the references and not at
  zero, and it runs in `x - centre`. Where the previous start led to
  the same root, the estimate agrees with the previous one to the
  tolerance of the iteration, not bit for bit. Where the fitted
  parabola has its vertex between zero and the references, the call
  now returns the root among the references and returned the other
  one before.
- **Indices.** `EDMDResult.eigenfunction` no longer accepts a negative
  index.
- **Last digits.** `skewness` moves by about one unit in the last place at
  unit scale; `excess_kurtosis` does not. The estimate of `fit_ar1`, the
  bounds of the confidence sequences, the L-moments of orders two and
  above, the results of `robust_location` and the restricted mean and
  the log-likelihoods of `fit_common_mean` agree with the previous ones
  to rounding near the origin.
- **Guide.** The large-offset example of
  `docs/foundations/descriptive-statistics.md` showed an error of `8.8e-08`
  for the two-pass skewness; it now prints that the error is below
  `1e-12`.

### Not repaired

Measured on the repaired code:

- `Gamma(shape).entropy` is `nan` for a shape of `1e16` and above (the
  value there is near twenty); up to `1e14` it is right to ten digits.
- `Triangular.log_pdf` keeps the product of two widths:
  `Triangular(w, 2w, 4w).log_pdf(3w)` is `-inf` at `w = 1e200` and raises
  `ZeroDivisionError` at `w = 1e-200`.
- `Uniform(-1e308, 1e308)`, whose width overflows, has `pdf(0) = 0.0` and
  `cdf(0) = 0.0`; the mean is right.
- The mixture, empirical, truncated and maximum-entropy laws keep
  `std = sqrt(variance)`.
- Items 45 and 46: the cubic gain fit and the joint inverse prediction
  of several channels. The inverse prediction of the cubic gain model
  could not be examined beyond an offset of `2^5`, because its fit is
  refused; it builds a quadratic fit without a centre and takes the
  previous path. A quadratic gain fit with several inputs or more
  channels than inputs was not run with moved references.
- The fits that the errors-in-variables, quadratic, readings and
  separate-covariance modules convert to a `MatrixGainFit` carry no
  centre and take the previous path of the inverse prediction. They have
  not been examined with data far from zero.
- **Campaign records.** The `fit` mapping of a calibrate event has
  three new keys, `centre`, `centred_intercept` and
  `centred_covariance`, and the hash of an event that holds them
  differs from the one the previous code would have written for the
  same data. A saved campaign is verified against the hashes it
  holds, so a record written before is read and resumed as before;
  its line has no centre, and its inference far from zero is
  refused until the calibration is repeated.
- With the indications moved as well as the references, the value of
  the line at the centre is rounded to the spacing of the
  indications. The uncertainty of an inverse prediction then loses
  digits in proportion to the offset: `2.7e-6` for indications near
  `2^41`.
- With the readings moved as well as the references, the variance of
  item 36 agrees with the unmoved one to a relative `5e-8` at `2^30` and
  `5e-5` at `2^40`, which is a loss in proportion to the offset.
- The universal confidence sequence refuses readings beyond about `1e150`
  and `impute_multivariate_normal` a variable of magnitude outside
  `2^-100` to `2^100`, where each could scale its data.
- The optimizers behind a selected smoothing parameter and the EM
  iteration stop at finite tolerances, so that selected values agree
  across origins to about five digits, not to rounding. The tests compare
  fixed smoothing parameters with exact references and say so.
- The stopping rule of `minimize_bfgs` (ADR-0494, items 8 and 9) is
  unchanged; item 7 of this record repairs its effect in one caller.
- `mean_residual_life` with its default thresholds returns other
  thresholds for moved data, because the grid from the smallest
  observation is rounded at the offset. The mean excess at each
  threshold it returns is the exact one to `2e-16`, before and after
  this record.
- `impute_normal_rows` keeps the moments that item 42 replaced in
  `fit_common_mean`. For twelve rows multiplied by `2^332` it raises
  "observed-row covariance is not positive definite", at `2^531`
  "-inf + inf in fsum" and at `2^-332` `ZeroDivisionError`. At `2^100`
  and at offsets up to `2^40` its draws follow the data to the rounding
  of the moved values. The screen does not call it.
- `concordance_interval` at an offset of `2^40` differs from the
  unmoved value in its seventh digit, a loss in proportion to the
  offset.
- The inline expressions `sqrt(fsum(v * v))` that remain in the library
  are the subject of ADR-0502.

Leads that were noted while the repairs were made and have not been
examined: `fit_from_quantiles` with quantile statements near `1e200`;
`inverse.sampling.laplace.sample_moments` and `laplace_approximation`,
`uq.monte_carlo.stein.estimate_zero_variance` and `central_hessian` at
extreme units; the Laplace approximation of `stats.inference` at scales of
`1e-100` and below; `ar1_score` and `ar1_observed_information` called
directly on a record at an extreme unit; `concordance_interval` for two samples whose magnitudes differ by more
than about `2^511`; the default thresholds of `mean_residual_life` for
data near the largest double; `fit_common_mean` where a covariance is
subnormal; the variance of `dispersion_ellipse` for data whose offset
is far above its spread.

## Verification

"Before" is the code preceding this record; for the five files of items
37 to 42 it is the code with items 1 to 34 repaired. Each test file was run
against both trees with the same command. Failed counts include failed
subtests; a subtest that passes is counted with the passed ones. An error
in the "before" column is a test class whose set-up calls a method that
this record adds.
`tests/test_assurance_guard_multivariate_kde_fields.py` passes on both
trees: it pins that a kernel density assembled from the seven fields it
had before this record evaluates as before, which a first form of the
repair of item 11 did not.

| Test file | Before | After |
|---|---|---|
| `tests/test_assurance_guard_agreement_origin.py` | 26 failed, 11 passed, 23 subtests | 14 passed, 46 subtests |
| `tests/test_assurance_guard_ar1_origin.py` | 18 failed, 7 passed, 10 subtests | 7 passed, 28 subtests |
| `tests/test_assurance_guard_bandwidth_scale.py` | 77 failed, 11 passed, 87 subtests | 17 passed, 158 subtests |
| `tests/test_assurance_guard_bayesian_gp_inputs.py` | 8 failed, 5 passed, 5 subtests | 7 passed, 11 subtests |
| `tests/test_assurance_guard_campaign_inverse_origin.py` | 21 failed, 4 passed, 2 subtests | 11 passed, 16 subtests |
| `tests/test_assurance_guard_common_mean_scale.py` | 10 failed, 5 passed, 2 subtests | 6 passed, 11 subtests |
| `tests/test_assurance_guard_concordance_scale.py` | 10 failed, 6 passed, 3 subtests | 8 passed, 11 subtests |
| `tests/test_assurance_guard_confidence_sequence_origin.py` | 31 failed, 18 passed, 13 subtests | 21 passed, 41 subtests |
| `tests/test_assurance_guard_correlation_scale.py` | 72 failed, 8 passed, 54 subtests | 8 passed, 126 subtests |
| `tests/test_assurance_guard_dispersion_ellipse_scale.py` | 9 failed, 6 passed, 4 subtests | 8 passed, 11 subtests |
| `tests/test_assurance_guard_distance_correlation.py` | 27 failed, 7 passed, 21 subtests | 8 passed, 47 subtests |
| `tests/test_assurance_guard_distribution_moments.py` | 272 failed, 10 passed, 399 subtests | 16 passed, 665 subtests |
| `tests/test_assurance_guard_distribution_moments_bounded.py` | 74 failed, 9 passed, 87 subtests | 11 passed, 159 subtests |
| `tests/test_assurance_guard_distribution_moments_discrete.py` | 14 failed, 6 passed, 32 subtests | 7 passed, 45 subtests |
| `tests/test_assurance_guard_edmd_index.py` | 2 failed, 4 passed, 3 subtests | 4 passed, 5 subtests |
| `tests/test_assurance_guard_effect_size_scale.py` | 24 failed, 8 passed, 24 subtests | 9 passed, 47 subtests |
| `tests/test_assurance_guard_euclidean_norm.py` | 25 failed, 12 passed, 10 subtests | 14 passed, 33 subtests |
| `tests/test_assurance_guard_extremes_scale.py` | 32 failed, 6 passed, 19 subtests | 9 passed, 62 subtests |
| `tests/test_assurance_guard_gp_output_scale.py` | 7 failed, 4 passed, 10 errors, 4 subtests | 17 passed, 35 subtests |
| `tests/test_assurance_guard_huber_origin.py` | 9 failed, 5 passed, 6 subtests | 6 passed, 14 subtests |
| `tests/test_assurance_guard_incomplete_normal_origin.py` | 37 failed, 9 passed, 13 subtests | 10 passed, 49 subtests |
| `tests/test_assurance_guard_kernel_regression_origin.py` | 71 failed, 10 passed, 30 subtests | 11 passed, 100 subtests |
| `tests/test_assurance_guard_line_inverse_origin.py` | 62 failed, 20 passed, 13 subtests | 34 passed, 69 subtests |
| `tests/test_assurance_guard_line_posterior.py` | 12 failed, 6 passed, 12 subtests | 6 passed, 24 subtests |
| `tests/test_assurance_guard_matrix_gain_inverse_origin.py` | 18 failed, 8 passed, 16 subtests | 9 passed, 33 subtests |
| `tests/test_assurance_guard_matrix_gain_origin.py` | 33 failed, 10 passed, 16 subtests | 11 passed, 48 subtests |
| `tests/test_assurance_guard_mcmc_diagnostics.py` | 113 failed, 19 passed, 128 subtests | 27 passed, 233 subtests |
| `tests/test_assurance_guard_modal_mac.py` | 30 failed, 6 passed, 10 subtests | 8 passed, 38 subtests |
| `tests/test_assurance_guard_moment_refusals.py` | 9 failed, 5 passed, 85 subtests | 7 passed, 92 subtests |
| `tests/test_assurance_guard_multivariate_kde_fields.py` | 3 passed, 4 subtests | 3 passed, 4 subtests |
| `tests/test_assurance_guard_multivariate_kde_scale.py` | 16 failed, 10 passed, 41 subtests | 12 passed, 55 subtests |
| `tests/test_assurance_guard_observed_order.py` | 5 failed, 6 passed, 25 subtests | 9 passed, 27 subtests |
| `tests/test_assurance_guard_polygon_area_origin.py` | 77 failed, 8 passed, 252 subtests | 9 passed, 328 subtests |
| `tests/test_assurance_guard_quadratic_gain_inverse_origin.py` | 37 failed, 11 passed, 9 subtests | 19 passed, 44 subtests |
| `tests/test_assurance_guard_quantile_types.py` | 38 failed, 6 passed, 411 subtests | 6 passed, 449 subtests |
| `tests/test_assurance_guard_rank_correlation.py` | 10 failed, 7 passed, 14 subtests | 9 passed, 22 subtests |
| `tests/test_assurance_guard_reliability_variance.py` | 49 failed, 12 passed, 19 subtests | 15 passed, 65 subtests |
| `tests/test_assurance_guard_robust_location_offset.py` | 4 failed, 4 passed, 3 subtests | 4 passed, 7 subtests |
| `tests/test_assurance_guard_robust_mean_scale.py` | 21 failed, 9 passed, 29 subtests | 13 passed, 46 subtests |
| `tests/test_assurance_guard_shape_moments_scale.py` | 33 failed, 7 passed, 10 subtests | 7 passed, 43 subtests |
| `tests/test_assurance_guard_sparse_distillation.py` | 10 failed, 5 passed, 18 subtests | 11 passed, 22 subtests |
| `tests/test_assurance_guard_spline_origin.py` | 27 failed, 10 passed, 19 subtests | 11 passed, 45 subtests |
| `tests/test_assurance_guard_three_point_quantiles.py` | 60 failed, 11 passed, 936 subtests | 11 passed, 996 subtests |
| `tests/test_assurance_guard_triangular_scale.py` | 467 failed, 9 passed, 733 subtests | 9 passed, 1200 subtests |
| `tests/test_assurance_guard_vif_origin.py` | 176 failed, 9 passed, 182 subtests | 11 passed, 519 subtests |
| `tests/test_assurance_guard_warped_gp_scale.py` | 17 failed, 7 passed, 7 subtests | 8 passed, 23 subtests |

Further checks:

- The 46 test files of the table and the tests of the screen, on Linux
  under Python 3.11 and under Python 3.13: 525 passed and
  6152 subtests passed under each.
- 302 mutants of the repaired lines are registered in
  `tools/mutation_check.py` under names that begin with `adr0501_`. Each
  was run against the tests named for it, and each is killed. Eleven
  further mutants are not registered; the progress document describes
  them.
- The screen of ADR-0502 with the same tool on the code before this
  record and on the repaired code: 80 of 357 functions reported before,
  53 of 357 after.
- The whole suite on Windows and on Linux is run on the commit that
  reaches the main branch; the gate status of the progress document
  gives its totals and the commit.
- `ruff check .` and `mypy src/uncertis` report nothing.

Not verified here: the behaviour at units and offsets other than those
of the tests; that the five mutants claimed to be equivalent are
equivalent; the selected smoothing parameters and fitted
hyperparameters beyond the digits that their searches resolve.

## References

- ADR-0048, ADR-0479, ADR-0481, ADR-0494, ADR-0499, ADR-0500, ADR-0502.
- `docs/research/numerical-assurance-progress.md`.
