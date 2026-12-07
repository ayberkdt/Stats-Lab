# ADR-0499: Surrogate and statistics routines whose answer changed with the unit of the data

- Status: Accepted
- Date: 2026-12-07

## Context

After the boundary tests of ADR-0497 and ADR-0498 the modules behind
those guards were read line by line for the faults the tests had kept
finding: a quantity squared before it is scaled, a tolerance with an
absolute floor, a check that runs after the shortcut it should guard, a
refusal that passes on the message of a routine below. This record covers
the surrogate models of `uq` (`uq.surrogates.gp_bayes`,
`uq.surrogates.reduced_order`, `uq.surrogates.physics_informed`) and four
modules of `stats` (`stats.descriptive.streaming`,
`stats.distributions.derived.truncated`,
`stats.inference.bayesian.elicitation`, `stats.causal.discrete`) with two
smaller ones (`stats.generative._jet`, `stats.inference.mcmc.hamiltonian`).
ADR-0500 covers calibration, experimental design, instrument models and
figures. Each finding was reproduced on the previous code before any
change and has a test that fails on it. Severity follows ADR-0481: P0 is a
wrong answer reported as success, P1 a wrong answer or a false refusal in
ordinary use, P2 a loss of accuracy or a misleading report, P3 a
malformed-input or documentation matter.

Bayesian and Student-t Gaussian processes:

1. **Predictive quantiles of small outputs (P0).** The predictive quantile
   of `fit_bayesian_gp` bisected until the bracket was narrower than
   `1e-13 max(1, |mid|)`: an absolute width of `1e-13` for every quantile
   below one. For seven points of `sin(6 x) + x / 2` multiplied by `1e-12`
   the median came back at a predictive probability of `0.75`; multiplied
   by `1e-14` the 2.5 % quantile had a probability of `1.2e-10` and the
   median and the 97.5 % quantile were one number. `predictive_interval`
   uses the same search.
2. **The Student-t process likelihood for many degrees of freedom (P0).**
   `student_t_process_log_marginal_likelihood` formed
   `lgamma((nu + n) / 2) - lgamma(nu / 2)` by subtraction. On a case whose
   Gaussian limit is `-6.82045` it returned `-6.8218` for `nu = 1e12`,
   `-5.339` for `1e16`, `-149.46` for `1e18` and `-2422.1` for `1e300`.
   `fit_student_t_process` reports its log likelihood through the same
   function.
3. **Infinite degrees of freedom and an asymmetric covariance in
   `validate_emulator_moments` (P3).** `degrees_of_freedom=inf` raised
   "nu2 must be finite", a message of the F law; a covariance that is not
   symmetric was accepted although the docstring calls it symmetric.
4. **A classifier start outside the search box (P2).**
   `fit_laplace_gp_classifier(optimize=True)` with `length_scales=(1e5,)`
   or `signal_variance=1e10` raised "x0 must lie inside the bounds" from
   the optimiser.
5. **Standardising outputs of extreme magnitude (P2).** Outputs
   multiplied by `1e-170` were refused with "values must not be constant"
   (their squares underflow) and outputs multiplied by `1e160` raised a
   bare `OverflowError`, in `fit_bayesian_gp`, `fit_student_t_process` and
   `fit_warped_gp`.
6. **Box-Cox arguments (P3).** `box_cox(2.0, nan)` and `box_cox(2.0, inf)`
   returned NaN, `inverse_box_cox` returned NaN or infinity for a
   non-finite argument, and `box_cox(1e10, 100.0)` and
   `inverse_box_cox(1e5, 0.001)` raised a bare `OverflowError`.
7. **`gp_sobol_posterior(relative_jitter=nan)` (P3)** was refused with
   "matrix must be positive definite".
8. **The class probability at a large latent variance (P2).**
   `predict_proba` documents an error of `1e-9`. Its Simpson rule on 600
   intervals over nine standard deviations is too coarse for the sigmoid
   once the latent variance passes a few hundred: the error was `5.3e-9`
   at a latent variance of 400, `1.5e-6` at 1000 and `3e-3` at `3.8e5`.

Reduced-order and physics-informed models:

9. **`fit_pod` at large and small snapshots (P0).** The energy fractions
   are ratios of squared singular values. For twelve snapshots multiplied
   by `1e160` every fraction was NaN and `energy=0.99` selected rank 1
   where the same data at unit scale select rank 2; multiplied by `1e-200`
   a fixed rank raised `ZeroDivisionError` and `energy=0.99` refused with
   "snapshot data have zero energy".
10. **`fit_sindy` returned the zero model for small states (P0).** For the
    rotation `x' = -y`, `y' = x` on a circle of radius `1e-170` the
    coefficients were all zero, both equations were reported as converged
    and the relative residuals were zero: the squares in the Gram matrix
    underflow, every column is taken for a zero column, and so is the
    residual. At a radius of `1e160` the fit raised
    `ValueError("-inf + inf in fsum")`.
11. **`fit_pinn_1d` converged on a loss that is identically zero (P0).**
    With `PINNLossWeights(0, 0, 0)` and one condition the fit returned
    `converged=True`, "gradient tolerance met", zero iterations and a loss
    of zero, while the residual loss of the returned network was `2.67`
    and its condition loss `1.0`. The same happened with a data weight
    alone and no data, and with every condition at weight zero. The
    docstring promises a `ValueError`; the check looked at the residual
    weight only.
12. **A malformed domain of `fit_pinn_1d` (P3).** `domain=(0.0,)` raised
    `IndexError`; a domain of three entries was accepted.
13. **`ReducedModel.simulate` let an overflow escape (P2).** The docstring
    says the run stops and reports it as soon as a state is not finite. An
    operator with entries of `1e200` raised
    `ValueError("-inf + inf in fsum")`; only `OverflowError` was caught.
14. **`select_operator_inference_regularization` named the wrong reason
    (P3).** Derivatives shorter than the snapshots, or rows of the wrong
    width, were reported as "every candidate regularization failed or
    diverged": the loop over the candidates swallowed the shape checks of
    the fit.
15. **`eigen_general` of small and large matrices (P2).** A matrix with
    entries of order one times `1e-200` ended with "QR iteration did not
    converge"; times `1e-160`, and from `1e160` upwards, it raised a bare
    `OverflowError`.
16. **`rbf_dictionary` with a width of `1e-200` (P3)** raised
    `ZeroDivisionError` when called.
17. **Empty inputs of `fit_deeponet` (P3).** No query points raised
    `ZeroDivisionError`; no sensors raised "layer widths must be positive
    integers".
18. **`deeponet_relative_error` of small targets (P2).** Targets of
    `1e-170` were refused with "the targets are identically zero".
19. **A physics model that returns NaN in `fit_residual_hybrid` (P3)** was
    refused with "scores[0] must be finite", a name of the internals.
20. **Malformed test sets of `compare_physics_ml_hybrid` (P3).** A test
    set without its targets raised "too many values to unpack" and a list
    in place of the mapping raised `AttributeError`; the docstring says
    `ValueError`.

Streaming accumulators and truncated laws:

21. **The correlation of perfectly correlated data changed sign (P0).**
    `RunningCovariance.correlation` of the pairs `(s i, s i)`,
    `i = 1..5`, returned `-1.0` for `s = 1e160`: the comoments overflow,
    their ratio is NaN, and `max(-1, min(1, nan))` is `-1`. For
    `s = 1e-170` it refused with "correlation is undefined for zero
    variance". In the same class a negative index counted from the end,
    the covariance returned an overflowed comoment, and two readings near
    `1.7e308` of opposite sign gave a mean of `-inf`.
22. **The mean of subnormal data left the data range (P2).**
    `RunningMoments([5e-324, 1e-323]).mean` was `0.0`, below the smallest
    reading.
23. **The weighted mean overflowed where the plain one does not (P2).**
    `WeightedRunningMoments` of `1.7e308` and `-1.7e308` with equal
    weights had a mean of `-inf` (also after `merge`) and a variance of
    `inf`; `RunningMoments` gives 0 for the same readings.
24. **A state the accumulator wrote could not be read back (P2).** For
    the readings `(0, 0)` and `(1e-200, 1)` the variance of the first
    coordinate underflows to zero while the comoment does not, and
    `RunningCovariance.from_state` refused the output of `to_state` with
    "exceeds the Cauchy-Schwarz bound 0.0".
25. **A truncated law on a tiny or deep-tail window was refused (P1).**
    `Truncated(Normal(0, 1), 40, 41)`, the half line beyond `38.5`, the
    windows `(-1e-300, 1e-300)` and `(0, 1e-17)`, and
    `Truncated(Exponential(1), 800, 810)` were refused with "the
    truncation interval has zero probability". The masses are positive
    and representable in logarithms; the check on the difference of two
    distribution-function values ran before the logarithmic branch, which
    these windows therefore never reached.
26. **Wrong quantile and moments on a tiny window (P0).**
    `Truncated(Normal(0, 1), 0, 1e-15).quantile(0.5)` returned
    `5.5658e-16`; the density is flat there and the median is `5e-16`.
    The mean was `5.414e-16` and the variance `1.019e-31` (exact
    `8.33e-32`). The target `F(lower) + p Z` loses the small mass `Z` to
    rounding.
27. **A confidence just below one in the Wilson interval (P3).**
    `ExceedanceCounter.wilson_interval(confidence=0.9999999999999999)`
    raised `StatisticsError` with the message of the normal quantile.

Expert elicitation, discrete causal tables, jets and the Hamiltonian
sampler:

28. **A log-uniform bin with a negative variance (P0).** The background
    bins of `cooke_decision_maker_law(..., background="log-uniform")`
    formed their variance as the second moment minus the squared mean:
    the bin `(1, 1 + 1e-8)` had a variance of `-4.99e-9` (exact
    `8.33e-18`) and the bin `(1e8, 1e8 (1 + 1e-6))` one of `1158404`
    (exact `833.3`).
29. **A fitted uniform law that does not contain a stated value (P1).**
    `fit_from_quantiles("uniform", (0.1, 0.5, 0.9), (0, 10, 10.5))`
    returned `Uniform(0.2708, 13.396)`, whose distribution function at the
    stated `0` is zero. The fitting routine documents a `ValueError` for
    this case and had no check.
30. **The Simpson-reversal flag for small rates (P2).**
    `compare_naive_and_adjusted` tested the product of the naive and the
    adjusted difference. With the outcome rates of the kidney-stone table
    multiplied by `1e-170` the differences were `-4.57e-172` and
    `5.37e-172` and the flag was false.
31. **A causal model that the constructor accepts and no method can use
    (P1).** Rows that sum to `1 + 9e-10` are inside the documented
    tolerance of `1e-9`; with three such roots `joint()`,
    `interventional_joint`, `interventional_distribution` and
    `intervene(...).joint()` raised "probabilities sum to
    1.0000000027000002, not one".
32. **`fit_from_quantiles` at extreme magnitudes (P2).** Statements of
    order `1e200` raised `OverflowError` for the lognormal, Weibull and
    gamma families; of order `1e-200` the gamma family raised
    `ZeroDivisionError` and the other two "no admissible law reproduces
    these quantile statements" although an exact law exists.
33. **Opinion pools whose weights or scales are large or small (P2).**
    Weights `[1e308, 1e308]` raised `OverflowError` in
    `linear_opinion_pool`, `logarithmic_opinion_pool` and
    `quantile_average`, and `[5e-324, 1e308]` raised "weights must be
    positive"; a logarithmic pool of normal laws raised
    `ZeroDivisionError` for standard deviations of `1e-200` and
    `OverflowError` for `1e160`.
34. **Cooke's method at extreme magnitudes (P2).**
    `cooke_intrinsic_ranges` with quantiles up to `1e308` and a
    log-uniform background raised `OverflowError`, as did
    `cooke_decision_maker_law` with weights `[1e308, 1e308]`;
    `cooke_weights` of two experts with calibration and information of
    `1e-200` refused with "every expert has weight zero at this cut-off".
35. **Arguments of the pool of normal laws that were not checked (P3).**
    For normal laws `tail=5.0` and `panels_per_law=1` were accepted,
    although the docstring promises a `ValueError`: the closed form
    returned before the checks. `panels_per_law=4.9` was truncated.
36. **`JointTable.from_counts` with counts of `1e308` (P3)** raised
    `OverflowError`.
37. **An unknown outcome variable in `compare_naive_and_adjusted` (P3)**
    raised `ValueError` with "1 is not a value of 'Q'"; the docstring says
    `KeyError`, which an unknown treatment variable already raised.
38. **The logarithm of a jet at the edge of the domain (P3).**
    `log` of a jet with value zero and `log1p` at `-1` raised a bare
    `ZeroDivisionError`; the same call on a float raises `ValueError`.
39. **The Hamiltonian sampler hid why a gradient is unusable (P2).** A
    gradient callback that raises, returns a vector of the wrong length
    or returns a string was reported as "gradient is not finite at the
    initial point".
40. **`metric="unit"` with `initial_inverse_metric` (P3).** The argument,
    documented as the starting inverse metric, was ignored and not
    checked.

## Decision

1. The bisection stops when the bracket is `1e-13` times its initial
   width, which is built from the component standard deviations and the
   spread of the component means, and when the midpoint is no longer
   strictly inside the bracket. The error follows the spread of the
   mixture; the docstring says so.
2. The normalizer subtracts the two `lgamma` values directly below
   `nu = 40` and uses the difference of their Stirling series beyond, in
   which the large terms cancel analytically. The docstring states the
   switch and the truncation error.
3. Infinite degrees of freedom are the Gaussian case and use the
   chi-square reference. A covariance is refused when two mirrored entries
   differ by more than `1e-8 sqrt(V_ii V_jj)`; the bound follows the scale
   of the covariance, so a covariance of tiny variances is not refused for
   its rounding.
4. The start of the classifier's optimiser is clipped into the search box
   `[exp(-5), exp(5)]`; the docstring says so.
5. The outputs are multiplied by a power of two before they are
   standardised, and constant outputs are recognised by their extremes. A
   sample standard deviation outside `[1e-140, 1e140]` is refused with a
   message that names it.
6. `box_cox` and `inverse_box_cox` refuse non-finite arguments and report
   a transform that is not representable as a `ValueError`.
7. `relative_jitter` must be positive and finite.
8. For a latent variance above 100 `predict_proba` evaluates the
   equivalent integral of the sigmoid's derivative against the normal
   survival function by the trapezoid rule with step `1/4` on
   `|t| <= 45`. The docstring states both rules and their errors, and the
   test compares with a reference at 30 digits.
9. Energy fractions, the selected rank and the truncation error are
   formed from singular values divided by the largest one. Data that are
   exactly zero keep the refusal.
10. The library columns are scaled by powers of two before the Gram
    matrix is formed, the derivative columns likewise, and the residual is
    measured in the scaled variables. States or derivatives that cannot
    be scaled into range are refused. The scaled columns of the residual
    are formed once per fit.
11. `fit_pinn_1d` refuses a loss without an active term: the residual
    weight, the condition weight with the weights of the conditions, and
    the data weight with the presence of data are all read.
12. The domain must have exactly two entries.
13. `ReducedModel.simulate` ends with `completed=False` for any
    arithmetic failure of a step.
14. The shapes are checked before a candidate is tried; only a numerical
    failure of a candidate counts against it.
15. `eigen_general` multiplies the matrix by a power of two that brings
    its largest entry near one, and scales the eigenvalues back. A result
    that is not representable is refused with a message that says so.
16. `rbf_dictionary` forms the exponent from the distance divided by the
    width, so no square of the width is taken.
17. Empty queries and empty sensors are refused by name.
18. The relative error is formed from targets divided by their largest
    magnitude.
19. The refusal says that the physics model must return finite values
    and shows the value it returned.
20. A malformed test set is a `ValueError` that names what is missing.
21. `correlation` refuses a comoment that overflowed, names the underflow
    when the readings vary and their variance is not representable, and
    takes the product of two roots where the product of the variances
    would be subnormal. `covariance` refuses an overflowed comoment. A
    negative component index raises `IndexError`. `push` and `merge`
    refuse a reading whose offset from the mean overflows, and leave the
    state unchanged.
22. The mean is formed without halving a subnormal shift and is clamped
    to the range of the readings where that range is known.
23. The weighted update halves the terms of an overflowing difference and
    recentres the stored shift when the offset leaves the double range.
    `variance` raises `ValueError` where the result is not finite.
24. The Cauchy-Schwarz test of `from_state` allows for the rounding and
    underflow of the accumulator's own updates. A state that violates the
    bound by more than that is still refused.
25. A window is refused only when its mass is zero in logarithms as well.
    Otherwise the law is built from the logarithmic mass; where the two
    logarithmic tails are equal the mass is the integral of the density.
26. Quantile and inverse survival function solve
    `F_T(x) / p - 1 = 0` by Brent's method over a map of `[0, 1]` onto
    the window, with the distribution function taken from the logarithmic
    branch. A half-infinite window is mapped from its finite bound with a
    length that is the larger of the bound's magnitude and the
    interquartile range of the base law, so the result does not depend on
    the unit of the law. Mean and variance are formed in units of the
    window.
27. Where `0.5 + 0.5 confidence` rounds to one, `wilson_interval` takes
    the critical value from the lower tail, `-z(0.5 (1 - confidence))`, so
    every confidence strictly below one is accepted.
28. The mean of a log-uniform bin uses `log1p` for a ratio up to two, and
    the variance a series in the logarithmic span below one and the
    product form above. The test compares with a reference at high
    precision and with the uniform limit; no variance is negative.
29. A fitted uniform, triangular or other linear-family law that does not
    contain a stated value is refused with a message that names the
    statement.
30. The flag reads the signs of the two differences.
31. A row inside the documented tolerance is divided by its sum, so every
    method sees rows that sum to one. The docstring says so.
32. The positive families are fitted in a unit that is a power of two
    near the statements, and the location-scale fit is free of the unit.
    Statements whose law is not representable are refused naming them.
33. Weights are divided by the largest before they are normalised; a
    weight that underflows against the largest is refused by name. The
    pool of normal laws is formed in units of the smallest standard
    deviation.
34. `cooke_intrinsic_ranges` refuses a range that overflows, naming the
    values; `cooke_weights` scales its products and the decision maker
    normalises its weights by the largest.
35. The arguments are checked before the closed form is taken; a
    `panels_per_law` that is not an integer is refused.
36. `from_counts` scales the counts by a power of two.
37. An unknown outcome variable raises `KeyError`, as an unknown
    treatment variable does.
38. The value of the jet is evaluated first, so the domain error is the
    `ValueError` of the float function.
39. The sampler keeps the failure of the gradient callback and reports
    it: that the callback raised, with its message, or that the length or
    type of its result is wrong.
40. `metric="unit"` with an `initial_inverse_metric` is refused.

## Consequences

- Results that change for existing callers: a predictive quantile of
  outputs far below one; the log likelihood of a Student-t process with
  `nu` beyond about `1e8`; `predict_proba` at a latent variance above 100;
  the energy fractions and the selected rank of `fit_pod` at extreme
  magnitudes; the quantile, the mean and the variance of a truncated law
  whose window carries little mass; the moments of a log-uniform bin.
- Refusals that are new: an asymmetric covariance in
  `validate_emulator_moments`; a PINN loss without an active term; a
  correlation or covariance whose comoments overflowed, where a number was
  returned; a vector whose offset from the running mean overflows, where
  `RunningCovariance` stored a mean of `-inf`; a negative component index
  of `RunningCovariance`; a weighted variance that is not finite; a fitted
  linear-family law that misses a statement; `metric="unit"` with an
  `initial_inverse_metric`; a `panels_per_law` that is not an integer.
- Refusals that keep their class and name the cause: an intrinsic range
  that overflows and weights that span more than the double range raise
  `ValueError` where `OverflowError` or "weights must be positive" was
  raised.
- Calls that returned a refusal and now return a result: truncated laws
  on deep-tail and tiny windows; `from_state` of a state with an
  underflowed variance; causal models whose rows are inside the tolerance;
  the fits, pools and Cooke weights at magnitudes between about `1e-200`
  and `1e200`.
- Restrictions that are stated, not removed: outputs with a sample
  standard deviation outside `[1e-140, 1e140]` are refused by
  `fit_bayesian_gp` and `fit_student_t_process`, which includes outputs
  of order `1e-160` and `1e150` that were fitted before; the correlation
  of readings whose comoments overflow is refused, not computed, and so
  is one whose variance underflows; `fit_sindy` keeps its threshold
  absolute on the coefficients, as documented, so at a state scale of
  `1e100` and above the constant column keeps a coefficient of rounding
  size that is far above the threshold in absolute terms.
- Open observations, recorded in the progress document and not changed
  here: `fit_gaussian_process` raises a bare `OverflowError` for outputs
  of order `1e160`, and `fit_warped_gp` is refused by it with "values are
  constant" for outputs of order `1e300` and `1e-300`; inputs of a
  Bayesian Gaussian process multiplied by `1e200` or `1e-200` are refused
  with "initial point must have a finite log-density";
  `distill_sparse_regression` raises a bare `OverflowError` for inputs
  whose monomials overflow; the reliability variance of the weighted
  accumulator cancels for a
  weight far below the others (`0.49996` for a weight of `1e-12`, exact
  `0.5`), which needs one more accumulated sum in the state;
  `Normal(0, 1e200).variance` raises `OverflowError`, so a truncated law of
  it cannot be built; `split_rhat`, `effective_sample_size` and
  `monte_carlo_standard_error` return NaN for chains of order `1e-170`
  and below and raise `OverflowError` for chains of order `1e160` and
  above, while the rank-normalised diagnostics do not depend on the
  scale; `triangular_from_quantiles` does not reproduce its statements
  for a law of width `1e-250`.

## Verification

"Before" is the code preceding this record and ADR-0500. Each test file
was run against both trees with the same command. Failed counts include
failed subtests; a subtest that passes is counted with the passed ones.

| Test file | Before | After |
|---|---|---|
| `tests/test_assurance_guard_gp_bayes.py` | 107 failed, 28 passed | 31 passed, 243 subtests |
| `tests/test_assurance_guard_reduced_order.py` | 61 failed, 14 passed | 22 passed, 111 subtests |
| `tests/test_assurance_guard_physics_informed.py` | 16 failed, 6 passed | 12 passed, 18 subtests |
| `tests/test_assurance_guard_streaming.py` | 881 failed, 17 passed | 27 passed, 3631 subtests |
| `tests/test_assurance_guard_truncated.py` | 49 failed, 7 passed | 18 passed, 279 subtests |
| `tests/test_assurance_guard_elicitation.py` | 64 failed, 19 passed | 27 passed, 133 subtests |
| `tests/test_assurance_guard_causal_discrete.py` | 10 failed, 10 passed | 13 passed, 30 subtests |
| `tests/test_assurance_guard_jet_hamiltonian.py` | 12 failed, 11 passed | 12 passed, 30 subtests |

Other checks of the repaired tree:

- The eight files together pass on Python 3.11, 3.12 and 3.13:
  162 tests, 4475 subtests on each.
- Every `tests/test_assurance_*.py` file with the documentation contract,
  the documentation examples and the API reference test, on Python 3.12:
  3473 passed, 14284 subtests, none failed.
- 83 mutants of the repaired lines are registered in
  `tools/mutation_check.py` under the names `adr0499_*`; a run of
  `tools/mutation_check.py --only adr0499_` kills all 83.
- The 24 test files outside the assurance tests that name one of the
  sixteen modules of this record and of ADR-0500 pass:
  730 tests, 17 skipped, 295 subtests.
- `ruff check .` reports no finding; `mypy src/uncertis` reports no issue
  in 1058 source files.

Not verified here: the whole test suite on Windows and on Linux, which
is run before the record reaches the main branch, and branch coverage
of the repaired lines, which the next whole-suite coverage measurement
gives.

## References

- ADR-0481, ADR-0497, ADR-0498, ADR-0500.
- `docs/research/numerical-assurance-progress.md`.
