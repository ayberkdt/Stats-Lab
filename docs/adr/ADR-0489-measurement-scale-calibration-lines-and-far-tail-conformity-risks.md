# ADR-0489: Measurement scale, calibration lines, and conformity risks in the far tail

- Status: Accepted
- Date: 2026-12-07

## Context

Four groups of routines in the measurement and risk packages gave a wrong
or loosely reported answer when a quantity was far from one in size, when
the references carried a large common offset, or when a risk was far below
one. Each item below was reproduced on the previous code before any change
and has a test that fails on it. Severity: P0 is a wrong result reported as
valid with safety or decision impact, P1 a wrong result reported as valid,
P2 a loss of accuracy or a failure that is reported, P3 a minor matter.

Measurement utilities:

1. **`degrees_of_equivalence` when one laboratory dominates (P1).** The
   variance of `d_i = x_i - mu` was formed as `v_i - 2 w_i v_i + u(mu)^2`
   with `v_i = u_i^2 + tau^2`, a difference of nearly equal numbers once
   one laboratory carries almost all of the weight. For results `10, 10.5,
   9.5, 10.25` with `u = [u1, 1, 1, 1]` (fixed effect), the relative error
   of `u(d)^2` was `1.1e-10` at `u1 = 1e-3` and `0.64` at `u1 = 1e-8`
   (the reported `u(d_0)` was `2.22e-16`, the exact value `1.73e-16`), and
   `ZeroDivisionError` at `u1 = 1e-50`. The same data with all results
   equal to `10` raised `ZeroDivisionError` from `consensus_value` at
   `u1 = 1`, `1e-3`, `1e-6`, `1e-12`, `1e-50` and `1e-150` (six of eight
   values); at `1e-3` and `1e-50` the failure is in `consensus_value`: the
   heterogeneity statistic was exactly zero and `(Q - (n - 1)) / Q`
   divided by it. In the differing-results case the failure at
   `u1 = 1e-50` came from the moment-estimator trace `S - sum(w^2) / S`,
   which cancels in the same way.
2. **`Quaternion.normalized` and `inverse` at extreme scale (P1).** The
   norm squared each component. For `(s, 2s, 2s, 4s)` the unit quaternion
   is `(0.2, 0.4, 0.4, 0.8)`; at `s = 1e-160` the answer was wrong by
   `4.5e-6` with no message, at `s = 1e-200` and `s = 1e-320` it raised
   "the zero quaternion has no direction", and at `s = 1e155` and `1e300`
   it raised `OverflowError`.
3. **`linear_design_criteria` depends on the units (P1).** The rank was
   decided against the largest eigenvalue of the information matrix, which
   is not unit free. For the rows `[1, x s]`, `x = 0, 1, 2, 3`, with unit
   variances, `s = 1e-6` gave rank 1, `rank_deficient=True`, A-optimal
   `inf` and D-optimal `-inf` for a well posed design (exact A-optimal
   `2.0e11`); `s = 1e-12` the same. With the rows multiplied by `1e-150`
   the call returned A-optimal `1.589744e299` for `4.818653e299` and
   D-optimal `-1375.8726` for `-1376.9815` with no flag, and with `1e150`
   it raised `OverflowError`.
4. **`welch_psd` at extreme amplitude (P2).** For a cosine of amplitude
   `1e-160` (64 samples, 1000 Hz) the bin that carries it was `0.988` of
   its exact value, off by `1.2e-2`, with subnormal arithmetic and no
   message; at amplitudes of `1e154` and above it raised `OverflowError`.

Calibration lines:

5. **`calibration_inverse_interval` at extreme response scale (P1).** For
   `x = 1, 2, 3, 4, 5.5, 7` and six indications, with the indications and
   the new reading multiplied by `sc`, `sc = 1` gives
   `[4.153911682872126, 4.821243557044985]`. At `sc = 1e-100` and `1e-150`
   the limits were both `4.487577619958556` with `bounded=True`, a
   zero-width interval; at `sc = 1e100` and `1e150` both were `nan` with
   `bounded=True`; at `1e200` and `1e300` the call raised `OverflowError`
   and at `1e-300` `ZeroDivisionError`.
6. **`york_line` stops on an absolute test in the slope (P1).** The
   iteration stopped when `|new - a| <= tol max(1, |new|)`, which is not a
   test when the slope is far below one. With the indications multiplied
   by `1e-15` the slope was off by `1.35e-7` with `u_x = 0.5` and by
   `4.85e-7` with `u_x = 0.1`, after one iteration with `converged=True`;
   at `1e-9` the error was `9.7e-12` (`u_x = 0.5`). The same errors came at
   `1e-100` and `1e-150`.
7. **An offset in the references costs digits (P2).** With the references
   shifted by `1e6`, `1e9` and `1e12` and spacing of order one:
   `ols_line` residual sum of squares was off by `4.5e-10`, `8.4e-7` and
   `3.8e-4`; `york_line` with `u_x = 0` had a minimum off by `8.6e-10`,
   `7.9e-7` and `7.1e-4` (slope off by `3.4e-10` at `1e12`) and with
   `u_x = 0.1` returned `converged=False` at `1e12`; `gls_line` had a slope
   off by `3.9e-10` at `1e6` and raised "the reference values are not
   distinct under the covariance" at `1e9` and `1e12`; the Fieller bounds
   about the mean in `calibration_inverse_interval` were off by `1.8e-10`,
   `3.4e-7` and `1.6e-4`. `polynomial_calibration` with the default
   `center=0` had a slope off by `1.1e-8` at an offset of `1e8` and raised
   "the design is rank deficient for this degree" at `1e12`.
8. **`gls_line` with a reference covariance is not unit free (P2).** The
   objective `r' (Sz + a^2 Sx)^-1 r` does not depend on the units of `x`
   and `z`, but the stopping and step tests of the Levenberg-Marquardt
   solver do. On 240 seeded problems with unit scales between `1e-6` and
   `1e6`, 75 ended with `converged=False` and a slope error between
   `3e-7` and `7e-2` (median `2.9e-3`) against a 40-digit minimiser of
   the exact objective, and the converged ones were off by up to `4.7e-6`
   (slope or intercept). Writing one problem in other units by exact
   powers of two changed the fitted slope by up to `1.2e-11` relative in
   the test that checks it.

Conformity risks in the tail:

9. **Scalar conformance probabilities and decisions lose every risk below
   `1e-16` (P1).** Risks were formed as `1 - p` or `p_hi - p_lo` from
   `NormalDist.cdf`. `conformance_probability(0, 1, lower=10, upper=10.5)`
   returned `0.0` for `7.576663e-24`; the upper-only case at `-8` returned
   `6.106e-16` for `6.221e-16`. `decide_conformity` on an accepting item
   with limits `[-10, 10]` reported specific risk `0.0` for `1.524e-23`
   and with only an upper limit of `12` `0.0` for `1.776e-33`; with limits
   `[-6, 6]` it was off by `5.6e-8` relative.
   `capability_conformance_probability(2.0, 3)` returned `0.0` for
   `1.776e-33`, and at `1.5` it was off by `1.3e-10` relative.
10. **Region risks in the tail (P1).** For a flat prior, unit standard
    deviation and a square of half-width `L`: `region_specific_risk`
    returned a consumer's risk of `2.5535e-15` at `L = 8` for
    `2.4884e-15`, `1.3323e-15` at `L = 10` for `3.0479e-23` and `1.3323e-15`
    at `L = 12` for `7.1059e-33`. `polyhedron_specific_risk` on the same
    box was off by `1.2e-5` relative at `L = 6` and returned `1.11e-16` for
    `2.488e-15` at `L = 8`. `ellipsoid_specific_risk` returned
    `consumer_risk = 0.0` for `1.9287e-22` (a unit disc, posterior
    standard deviation `0.1`, centred reading).
11. **`inspection_outcomes` cells (P2).** The cells for rejected and
    accepted non-conforming items came from `(1 - p_conforming) - risk`;
    their sum at limits `+-8` was `1.3323e-15` for `1.2442e-15`.
12. **`lot_global_risks` (P1).** The risks were `P(accept) -
    P(accept and conform)`. For two independent identical items with
    process standard deviation 1: error standard deviation `0.1`, limits
    `+-8`: consumer `1.2501e-13` for `5.2509e-16`, producer `1.2590e-13`
    for `1.4692e-15`; error standard deviation `0.2`, limits `+-10`: both
    about `1.2856e-13` for `1.0178e-23` and `1.9229e-22`. The reported
    `error_estimate` was `2.66e-15` while the error was `1.2e-13`, so it
    could not warn.
13. **`global_conformity_risks` (P1).** The integration had an absolute
    tolerance of `1e-15`. Against references built from tail functions
    only: the producer's risk was off by `6.9e-3` relative at
    `(sp, um, L) = (1, 0.01, 13)`, `8.5e-4` at `(1, 0.2, 9)`, `1.2e-3` at
    `(0.1, 0.01, 1)` and at `(1, 0.1, 8)`, and `2.7e-2` at `(1, 1, 13)`.
    At `(0.01, 0.1, 1)` the producer's risk was `6.35e-97` for `2.512e-23`:
    the integration never sampled the peak of the integrand.
14. **`ellipsoid_global_risks` (P1).** For a disc of radius `R` as tolerance
    and acceptance region, `q ~ N(0, I)` and error standard deviation
    `0.3`, the consumer's risk was off by `1.9e-6` relative at `R = 5`,
    `2.9e-5` at `R = 6` and `0.51` at `R = 7` (`3.743006e-12` for
    `7.611730e-12`), all with `converged=True` and a
    `series_error_bound` near `5e-14`, an absolute figure that cannot see
    such an error. At `R = 9` and error standard deviation `1` the
    consumer's risk was `-1.071e-12`, a negative risk, with
    `converged=True`.

## Decision

Measurement utilities.

1. **`degrees_of_equivalence`.** For the model-based uncertainty of the
   mean, `u(mu)^2 = 1 / sum_j v_j^-1` and `w_i v_i = u(mu)^2`, so
   `v_i - 2 w_i v_i + u(mu)^2 = v_i (1 - w_i)` and `1 - w_i = sum_(j != i)
   v_j^-1 / sum_k v_k^-1`, a sum of positive terms. The routine uses that
   form. For a maximum-likelihood fit with a positive `tau`, whose
   reported `u(mu)` is the observed-information value, the difference
   `u(mu)^2 - 1 / sum_j v_j^-1` is added. A standard uncertainty that is
   not a positive finite double is a `ValueError`. `consensus_value` takes
   `I^2 = 0` when the heterogeneity statistic is exactly zero, and the
   moment estimator's trace is evaluated as the equal sum
   `sum_i (w_i / S) sum_(j != i) w_j`.
2. **`Quaternion`.** `norm`, `normalized`, `inverse`, `from_axis_angle` and
   `from_rotation_vector` sum the squares directly while the sum of squares
   lies between `1e-280` and `1e280`, which keeps the values of ordinary
   quaternions bit for bit. Outside that range the components are
   multiplied by the exact power of two that brings the largest to
   `[1/2, 1)`, the norm is formed from those, and results are scaled back.
   A zero quaternion is refused as before; a norm above the largest double,
   or an inverse whose components leave the double range, is a
   `ValueError`.
3. **`linear_design_criteria`.** The rank is decided on the information
   matrix scaled to unit diagonal, `D^-1/2 F D^-1/2`, with the same
   threshold `1e-12 n` times the largest eigenvalue, so it does not depend
   on the units of the parameters. The eigenvalues come from one-sided
   Jacobi rotations on the whitened columns, whose stopping test is the
   cosine between two columns and so keeps the smallest eigenvalues
   accurate when columns differ by many orders of magnitude
   [REF-GOLUB-VANLOAN-2013, Section 8.6]. The rows are multiplied by an
   exact power of two before the matrix is formed and `trace(F^-1)` and
   `log det F` are transformed back exactly. The definition of
   `e_information_eigenvalue` is unchanged. A criterion of a full-rank
   design that leaves the double range is a `ValueError`; `inf` and `-inf`
   remain only for a rank-deficient design.
4. **`welch_psd`.** Samples whose largest magnitude lies outside
   `[1e-100, 1e100]` are multiplied by an exact power of two, and the
   density is scaled back. A bin that exceeds the largest double, or a
   spectrum whose largest bin is below the smallest normal double, is a
   `ValueError`. With `detrend="none"` a large constant offset reaches
   every bin through the rounding of the transform itself; the default is
   not changed, and the docstring says that `detrend="mean"` removes it.

Calibration lines.

5. **Centring and exact rescaling.** `ols_line` and `deming_line` form
   residuals from the deviations of the references and indications from
   their exact means (the correctly rounded mean, corrected by the
   rounding of the mean itself), so a common offset costs no digits.
   `york_line` iterates on centred data, rescaled by an exact power of two
   when the references or the indications lie outside `1e-50` to `1e50`,
   and scales the reported slope, intercept and covariances back; a value
   that is not representable is a `ValueError`.
   `calibration_inverse_interval` rescales the indications in the same
   way, works with references centred at their mean, and scales the
   leading coefficient of the Fieller set back; when that coefficient is
   not representable the call is refused with a `ValueError`.
6. **`york_line` convergence.** The iteration stops when
   `|new - a| <= tol max(|new|, 1e-8 sd(z) / sd(x))`. The floor is the slope
   scale of the data, so the test does not depend on the units of `x` or
   `z` and a slope of exactly zero is judged on the scale of the data.
7. **`gls_line`.** The references and indications are centred, and the
   linear solve uses the centred columns. With a reference covariance the
   Levenberg-Marquardt iteration runs on `x` and `z` divided by exact
   powers of two that bring both to unit size, the covariance matrices
   being divided by the squares; the result is scaled back. Problems that
   differ by a change of units by powers of two therefore map to the same
   scaled problem.
8. **`polynomial_calibration`.** The default `center=0` is kept, because
   the coefficients about zero are what the caller asked for. When the
   fit about zero is refused as rank deficient and a fit about the mean of
   `x` has full rank, the message says so and names `center` and the mean.
   The docstring states that about `log10(|mean(x) - center| / sd(x))`
   digits are lost.

Conformity risks.

9. **Tails on their own side.** One private helper returns, for a normal law
   and an interval, the probability of the interval and the probability of
   its complement, each as a sum or difference of tail probabilities taken
   on the side where they are small (`erfc` for both tails; for an
   interval above the mean `sf(low) - sf(high)`, below it `cdf(high) -
   cdf(low)`, and for an interval that contains the mean the difference of
   two `erf` values for the interval and `cdf(low) + sf(high)` for the
   complement). Every risk listed above takes its value from the
   complement and never from `1 - p`. A rectangle or a box under an
   uncorrelated law has the risk `-expm1(sum log1p(-q_i))` of the side
   complements `q_i`. `ellipsoid_specific_risk` keeps `1 - P` while the
   truncation bound and the rounding of one leave it a relative accuracy
   of `1e-10` or better, and otherwise sums the chi-square upper tails of
   the same mixture of [EQ-MEAS-CONF-060] directly, a sum of non-negative
   terms.
10. **New field `risk_resolution`.** `RegionSpecificRisk`,
    `PolyhedronSpecificRisk` and `EllipsoidSpecificRisk` gain the field
    `risk_resolution`, the absolute error that `consumer_risk` may carry.
    It is `4 eps` times the risk for the closed forms; `2e-15` for a
    region evaluated by the quadrature of `region_specific_risk`;
    `max(eps, 3 standard errors)` for the lattice estimate of a general
    polyhedron; and for an ellipsoid the estimated truncation of the
    upper-tail sum. A `consumer_risk` that does not exceed its
    `risk_resolution` is not resolved.

Global risks.

11. **`global_conformity_risks`.** The plain adaptive integration is run
    first, as before. If both risks are at least `1e-7` its result is
    returned unchanged. Otherwise both risks are integrated again as
    integrals of positive, log-concave integrands (the process density
    times the acceptance probability, or times the rejection probability,
    the latter a sum of two normal tails). Each integrand is located by a
    golden-section search for its peak, cut where its logarithm has fallen
    by 45, split at the peak and at geometrically spaced points, and
    integrated scaled by its own maximum, so a risk of `1e-30` is
    integrated as accurately as one of `1e-2`. The acceptance and
    conformance probabilities are closed forms. A risk below the smallest
    double is returned as `0.0`. If a piece shows no mass or the integral
    does not reach a relative `1e-9`, the call raises `ValueError`.
12. **`lot_global_risks`.** The difference of rectangle probabilities is
    kept when both risks are at least `1e-5` and the error standard
    deviation of every item is at least `0.1` of its process standard
    deviation. Otherwise each independent block gives its own risks. A
    block of one item uses the integrals of item 11; the lot risks are the
    sums `sum_b (prod_(b' < b) P(A_b')) r_b (prod_(b' > b) P(A_b' and
    C_b'))` of products of non-negative numbers. A block of two or more
    items keeps the rectangle probabilities and replaces a difference that
    is below `1e-4` of its minuend and below `1e-8` by the sum of the
    probabilities of disjoint regions (the first item whose value leaves
    its interval, on one side). The `error_estimate` of a single-item block
    is the quadrature estimate plus a rounding allowance, relative to the
    risk. A single-item block integrated this way is labelled `"adaptive"`
    in `methods`.
13. **`ellipsoid_global_risks`.** The consumer's risk is integrated over
    the accepted region of the readings and the producer's over the
    rejected region, each with the posterior non-conformance probability
    taken as the chi-square mixture of upper tails (non-negative terms), a
    polar rule in the angles and adaptive integration in the radius that
    is split at the roots where the posterior mean crosses the boundary of
    the tolerance region. The accepted-and-conforming probability is
    `P(accept) - consumer` or `P(conform) - producer`, whichever
    subtracts the smaller risk. The old fixed-node rule is kept, with its
    values unchanged, when `radial_order < 16` or when its integral changes
    by at most `1e-9` of the smaller risk after the radial nodes are cut by
    an eighth; otherwise the direct integrals are used. `converged` is true
    only when, for each risk, the radial error estimate plus the series
    truncation estimate is below `max(1e-8, 10 tol)` times the risk, every
    radial integral converged and the exact probabilities settled. The
    angular error is reported in `error_estimate` and is not part of
    `converged`. The new keyword `max_evaluations` (default 20,000) bounds
    the evaluations of the conformance probability that the direct
    integrals may use; when it is exceeded the result is the old rule's
    values with `converged=False`. `EllipsoidGlobalRisks` gains
    `radial_error_estimate` (`nan` when the old rule was kept).

## Consequences

- Changed values. `degrees_of_equivalence` and `consensus_value` change by
  rounding for ordinary data (up to `6.2e-13` relative in the 250 seeded
  fits compared; the quantities that were wrong are listed above).
  `consensus_value` returns `I^2 = 0` instead of raising when all results
  are identical. `linear_design_criteria` moves ordinary values by up to
  `8.8e-12` relative (the old values carried that error), and
  `e_information_eigenvalue` of a rank-deficient design is now exactly `0.0`
  where it was a rounding value of up to `2.7e-15`. `york_line` takes more
  iterations (up to 11 more in 240 fits, equal in 129) and its intercept
  moves by up to `1.3e-5` relative on ordinary data (`2.0e-5` with
  correlation), because the old test stopped early. `gls_line` with a
  reference covariance moves by up to `0.83` relative in the intercept on
  fits that had not converged, and 75 of 240 fits that were
  `converged=False` are now `True`. `ols_line`, `deming_line`,
  `calibration_inverse_interval` and the interval variants move by up to
  `3.4e-13` relative, `gls_line` without a reference covariance by up to
  `1.7e-12`. Risks above `1e-6` of the scalar, rectangle and box routines
  move too: in a table of 751 values above `1e-6`, 163 moved by more than 4
  units in the last place, by up to 2,171,308 for box risks; the old values
  carried that error. The ellipsoid specific risk of ordinary cases is bit
  for bit unchanged (80 of 80 values).
- Global risks keep their ordinary values bit for bit where the previous
  path is kept: 192 of 192 scalar cases with both risks at least `1e-7`,
  24 of 24 lot cases that take the rectangle difference, and 9 of 9
  ellipsoid cases that keep the fixed-node rule. All other values change,
  by the error they carried. Of 240 seeded lots, the 216 that changed
  differ from the old value by at most `1.5e-5` relative wherever the old
  risk was at least `1e-5`.
- New refusals. `degrees_of_equivalence` refuses a standard uncertainty that
  is not a positive finite double. `Quaternion` and `welch_psd` refuse
  results outside the double range; `welch_psd` now refuses an amplitude of
  `1e-160` where it returned a value off by `1.2e-2`.
  `calibration_inverse_interval`, `york_line` and `linear_design_criteria`
  raise `ValueError` for a quantity that is not representable (the interval
  at response scales of `1e-300`, `1e200` and `1e300` in the cases run).
  `global_conformity_risks` and a single-item block of `lot_global_risks`
  raise `ValueError` when an integral does not reach a relative `1e-9`.
  `polynomial_calibration` has the same refusal as before with a clearer
  message.
- New fields and keywords: `risk_resolution` on three result types,
  `EllipsoidGlobalRisks.radial_error_estimate`, the keyword
  `max_evaluations` of `ellipsoid_global_risks`. The label `"adaptive"` can
  appear in `LotGlobalRisks.methods`.
- Cost. 500 calls of `global_conformity_risks` on seeded problems took
  `3.95 s` and now take `27.1 s`: the 192 ordinary ones took `2.47 s` and
  take `2.96 s`; the other 308 took `1.48 s` and take `24.2 s`. 240 calls of
  `lot_global_risks` on seeded lots took `60.4 s` and now take `225.0 s`;
  the slowest single call took `11.8 s`. Disc cases of
  `ellipsoid_global_risks` that were `0.1` to `2.2 s` take `0.2` to `15.2 s`
  (for example `R = 7`, error `0.3`: `1.0 s` before, `8.4 s` after). The
  existing ellipsoid global test file took `32.4 s` and takes `124.8 s`, the
  lot test file `32.8 s` and now `111.5 s`, on a loaded machine. A call in
  which one risk is negligible next to the other, a three-component case
  with the acceptance ellipsoid scaled by five, took `1.3 s` before. It now
  takes `79 s` to `82 s`, exhausts `max_evaluations`, and returns
  `converged=False` with the values of the old rule, including a producer's
  risk of `-5.8e-7`. That value is not a risk (the probability of rejection
  is about `1.8e-8`); the old code returned it with `converged=True`. With
  `max_evaluations=2000000` the same call takes `407.7 s` and returns a
  producer's risk of `7.87e-22` and a consumer's risk of `0.339769` (the old
  rule gave `0.339772`) with `converged=True`, but its `error_estimate` is
  `5.7e-4`. Since `converged` requires the radial and series parts to be
  below `1e-8` of each risk, the rest is the angular estimate at
  `angular_order=8`, which is not part of `converged`; the consumer's risk
  is not known to better than that.
- Not changed here, repaired by ADR-0495. A general polyhedron (a face
  that is not parallel to an axis, or a correlated posterior) still takes
  `1 - P` from a lattice estimate. Its values are those of the old code; they remain wrong in the
  tail (see the table), and the new `risk_resolution`, three standard
  errors, is smaller than the true error in three of eight cases run (two
  tilted half-planes and one tilted square). The same
  holds for a rectangle under a correlated law, whose resolution is the
  quadrature's `2e-15`.
- Not changed. `polynomial_calibration` about zero still loses digits
  with the offset; only the message changed. `welch_psd` with
  `detrend="none"` still loses the non-DC bins in proportion to the
  offset. Offsets above `1e12` were not measured.
- Not verified. The new observed-information branch of
  `degrees_of_equivalence` (maximum-likelihood fits) has no exact
  reference of its own. The ellipsoid switching rule (the change of the
  fixed-node rule when its radial nodes are cut by an eighth) was
  calibrated on two-dimensional discs; anisotropic regions and three or
  more components have no independent reference for the rule. A correlated
  block of two or more items with a lot risk below `1e-8` had no
  independent reference either: the tests compared independent items.
  ADR-0496 built the references and repaired what they showed. The
  angular error of the ellipsoid integral is reported but not part of
  `converged`. `gls_line` with a reference covariance reaches `1.9e-7`
  relative against the exact minimiser on the 240 seeded problems, not
  the `1e-12` of the other fits.

## Verification

References are exact `Fraction` arithmetic on the float inputs, closed
forms, or `mpmath` at 50 digits or more built without the routine under
test. The test modules that need `mpmath` are skipped when it is not
installed. "Before" is the previous code on the same inputs. Failed counts
include failed subtests.

| Check | Before | After |
|---|---|---|
| `u(d)^2` of four laboratories, `u1 = 1e-3`, `1e-8`, `1e-50` | `1.1e-10`, `0.64`, `ZeroDivisionError` | `1.1e-16`, `1.0e-16`, `1.2e-16` |
| `degrees_of_equivalence`, all results equal, `u1 = 1` to `1e-150` | `ZeroDivisionError` in 6 of 8 | `1.4e-16` at most |
| `normalized` of `(s, 2s, 2s, 4s)`, `s = 1e-320` to `1e300` | error `4.5e-6` at `1e-160`, `ValueError`, `OverflowError` | `(0.2, 0.4, 0.4, 0.8)` to the last bit |
| Design `[1, x s]`, `s = 1e-6`: A-optimal | rank 1, `inf` | `2.000000e+11` (exact `2e11 + 0.7`) |
| Design with rows times `1e-150`, `1e150`: A, D | `1.59e299` (exact `4.82e299`); `OverflowError` | equal to the exact value to 7 digits |
| 160 seeded full-rank designs, worst relative error | `8.8e-12` | `2.5e-14` |
| `welch_psd`, amplitude `1e-160`, `1e154`, `1e155` | `0.988` of exact; `OverflowError`; `OverflowError` | `ValueError`; ratio `1.0`; `ValueError` |
| `calibration_inverse_interval`, `sc = 1e-150`, `1e150` | zero width; `nan` | `[4.153911682872127, 4.821243557044986]` and `[4.153911682872127, 4.821243557044985]` |
| `york_line` slope error, `sc = 1e-15` (`u_x = 0.5`, `0.1`) | `1.35e-7`, `4.85e-7`, `converged=True` after 1 iteration | `6.4e-18`, `3.7e-17`, 4 and 5 iterations |
| `ols_line` RSS error, offset `1e12` | `3.8e-4` | `8.8e-17` |
| `gls_line` at offset `1e9`, `1e12` | `ValueError` | slope `6.6e-16`, minimum `1.6e-15` |
| Fieller bounds about the mean, offset `1e12` | `1.6e-4`, `6.1e-5` | `2.4e-16`, `7.7e-16` |
| `gls_line` with covariance, 240 seeded problems | 75 not converged; converged worst `4.7e-6` | 240 converged; worst `1.9e-7` |
| `conformance_probability(0, 1, 10, 10.5)` | `0.0` | `7.576662960982503e-24` (exact `7.57666296098243e-24`) |
| `decide_conformity` risk, limits `+-10`; upper `12` | `0.0`; `0.0` | `1.523970604832119e-23`; `1.776482112077702e-33` |
| `region_specific_risk` square, `L = 8`, `10`, `12` | `2.55e-15`, `1.33e-15`, `1.33e-15` | `2.488e-15`, `3.048e-23`, `7.106e-33` |
| `polyhedron_specific_risk` box, `L = 6`, `8` | `3.9463046e-9`, `1.11e-16` | `3.9463506e-9`, `2.488384e-15` |
| `ellipsoid_specific_risk` far tail | `0.0` | `1.9287498479639178e-22` (exact `exp(-50)`) |
| `inspection_outcomes` non-conforming cells, `L = 8` | `1.3323e-15` | `1.2442e-15` |
| General polyhedron, half-plane `x + y <= 10`, `12` | `6.77e-14`, `0.0` (exact `7.69e-13`, `1.08e-17`) | unchanged: `6.77e-14`, `0.0` |
| `lot_global_risks`, `um = 0.1`, `L = 8`: consumer, producer | `1.2501e-13`, `1.2590e-13` | `5.250864e-16`, `1.469224e-15` |
| `lot_global_risks`, `um = 0.2`, `L = 10`: consumer | `1.2856e-13` (exact `1.0178e-23`) | `1.017832e-23` |
| `global_conformity_risks`, producer, `(1, 0.2, 9)` and `(0.01, 0.1, 1)` | relative errors `8.5e-4`, `1.0` | `1.1e-15`, `9.0e-16` |
| `ellipsoid_global_risks`, disc `R = 7`, error `0.3`, consumer | `3.743006e-12` (relative error `0.51`) | `7.611730e-12` (`3.9e-14`) |
| `ellipsoid_global_risks`, disc `R = 9`, error `1`, consumer | `-1.07e-12`, `converged=True` | `1.120751e-18` (`1.0e-14`) |
| `global_conformity_risks`, 7 cases down to `1e-40`, worst relative error | `1.0` (`6.35e-97` for `2.512e-23`) | `5.2e-15`; one consumer risk below the smallest double returned as `0.0` |
| `tests/test_assurance_measurement_scale.py` | 57 failed, 17 passed, 28 subtests passed | 22 passed, 80 subtests passed |
| `tests/test_assurance_calibration_scale.py` | 48 failed, 18 passed, 40 subtests passed | 20 passed, 88 subtests passed |
| `tests/test_assurance_conformity_tails.py` | 306 failed, 11 passed, 38 subtests passed | 19 passed, 336 subtests passed |
| `tests/test_assurance_global_risks.py` | 23 failed, 8 passed, 11 subtests passed | 11 passed, 31 subtests passed |

The lot, scalar and disc rows use the 50-digit references stored in the
test file; the scalar row was repeated with a second reference built from
tail functions only. For five discs (`R = 2`, `5` and `7` with error
`0.3`, `R = 9` with error `1`, `R = 7` with error `0.1`) a
two-dimensional integral of the Rice density, independent of any series,
agrees with the stored table to `2.9e-17` relative or better. The library
agrees with it to `6.6e-14` (consumer) and `3.5e-13` (producer) or better
on the four discs in the tail, and to `1.7e-12` and `8.2e-13` on the disc
`R = 2`, which keeps the fixed-node rule. The table values for the polyhedron rows are exact tail
probabilities of the half-plane.

Thirteen existing test files that exercise the changed code (two-sided,
lot, non-normal, stopping, ellipsoid, regions and the time-variant
reliability tests among them) pass on the new code.

## References

- [EQ-MEAS-ILC-004] and [REF-COX-2002] for the degrees of equivalence;
  [REF-DERSIMONIAN-LAIRD-1986] for the moment estimator whose trace is
  rewritten.
- [EQ-MEAS-TIME-013] for the quaternion norm and inverse.
- [EQ-DES-LIN-005], [REF-CHALONER-VERDINELLI-1995] and
  [REF-GOLUB-VANLOAN-2013, Section 8.6] for the design criteria and the
  one-sided Jacobi decomposition.
- [EQ-MEAS-SIG-003] and [REF-WELCH-1967] for the spectral density.
- [EQ-MEAS-CAL-001], [EQ-MEAS-CAL-003], [EQ-MEAS-CAL-016] and
  [EQ-MEAS-CAL-017], with [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004],
  [REF-SCHEFFE-1973] and [REF-CANTRELL-2008], for the lines, the York
  iteration, the generalised least squares line and the Fieller interval.
- [EQ-MEAS-CONF-001], [EQ-MEAS-CONF-002], [EQ-MEAS-CONF-041],
  [EQ-MEAS-CONF-051], [EQ-MEAS-CONF-060], [EQ-MEAS-CONF-061],
  [EQ-MEAS-CONF-070] and [EQ-MEAS-CONF-081], with
  [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4] and [REF-RUBEN-1962], for
  the conformity probabilities, the specific and global risks and the
  chi-square mixture.
- ADR-0479 for the acceptance-test rules these routines were checked
  against.
