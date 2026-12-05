# ADR-0186: Integrated quantities and the peak of a sampled curve

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`uq.gum.functional` (ADR-0172) propagates input uncertainty to a curve and
returns its full covariance, but two derived measurands that are asked for
most often from a measured curve had no uncertainty statement: the integral
of the curve and the value and time of its peak. The roadmap asks for "the
uncertainty of integrated quantities and derived cross-covariances" and for
"peak value and time of peak from samples, flagging ties and discontinuities".
An integral that treats correlated samples as independent understates the
uncertainty, and a peak time read from a parabola through three samples has
no uncertainty at all unless the sensitivities of the vertex are written down.

## Decision

1. **New module `uq.gum.curve_functionals` (layer 2)**, standard library
   only; it imports `core`, `numerics.linalg` and `uq.gum.monte_carlo`, and
   `tests/test_architecture.py` still passes.
2. **Integrals are linear functionals** [EQ-MEAS-GUM-027].
   `trapezoid_weights` (any strictly increasing grid) and `simpson_weights`
   (equally spaced, odd number of points; other grids are refused with the
   reason) give `w`; `integral_of_curve` returns `w^T y` with variance
   `w^T S w` for a full covariance, `functional_cross_covariance` returns
   `w_1^T S w_2` and `functional_sample_covariance` returns `S w`. The error
   of the quadrature rule itself is not part of the variance.
3. **Peak of a curve** [EQ-MEAS-GUM-028]. `peak_of_curve` takes the sample
   maximum and the vertex of the parabola through the maximum and its two
   neighbours (nonuniform spacing allowed). The sensitivities of the vertex
   time and value to the three samples are derived here and give the 2 x 2
   covariance `G S_3 G^T`; `peak_functional_covariance` gives the covariance
   of the peak with an integral. The interpolation is refused, with the
   reason in the result, for a tie of the maximum (optionally within a
   tolerance), a maximum at either end of the record and a non-concave
   triplet; the sample maximum and its standard uncertainty are still
   returned. The first-order uncertainty is conditional on the selected
   sample index.
4. **Checks by simulation** [EQ-MEAS-GUM-029]. `peak_monte_carlo` draws whole
   curves and re-selects the maximum in each, so it measures how often the
   selected sample moves; refused draws are counted, never dropped.
   `peak_coverage_study` and `integral_coverage_study` repeat the stated
   intervals over seeded records of a known curve and report coverage with
   its binomial standard error.
5. **Not decided here:** discontinuity detection (no threshold is defined for
   a jump of the samples, so none is flagged); peaks of nonuniformly noisy
   or non-normal curves; a peak from a fitted smoothing model.

## Consequences

- The integral uncertainty is exact for the rule and needs the full sample
  covariance; with a diagonal covariance it silently reproduces the
  independence assumption, so the covariance should come from
  `propagate_functional_gum` or `propagate_functional_mc` where the samples
  share inputs.
- The parabolic vertex is biased at second order when the noise is not small
  against the curvature, and the first-order uncertainty does not see the
  maximum moving to a neighbouring sample; the Monte Carlo check reports
  both effects.
- A tie within `tie_tol` refuses the interpolation; the time of the peak is
  then only known to the width of the tied block, which the result does not
  estimate.

## Verification evidence

`tests/test_uq_gum_curve_functionals.py` (30 tests). The roadmap stores no
fixture for an integral or a peak of a curve; expected numbers are closed
forms recomputed in the tests (relative 1e-12), and FX-02-SHARED-REF supplies
the covariance `[[5, 4], [4, 5]]`.

- FX-02-SHARED-REF: the two-point trapezoid integral on `[0, 2]` has variance
  18 = 4 x 4.5 (standard uncertainty 4.24264) against 10 if the two samples
  were taken as independent.
- Weights: trapezoid `(0.25, 0.75, 0.75, 1.25, 1.0)` on the grid
  `0, 0.5, 1.5, 2, 4`; Simpson `(h/3)(1, 4, 2, 4, 1)`; exact for lines and
  cubics respectively; iid variances `sigma^2 h^2 (m - 3/2)` and
  `sigma^2 (h/3)^2 (2 + 16 n_odd + 4 n_even)`; correlated variances equal an
  explicit double loop; the cross-covariance is symmetric and obeys
  Cauchy-Schwarz.
- Peak: a parabola on a nonuniform grid is recovered to `1e-11` (peak 7 at
  2.7); the uniform-grid vertex equals `h (y- - y+) / (2 den)`; the
  sensitivities equal central differences to `1e-6`; the iid variances of
  time and value and their covariance equal the hand-derived partials to
  `1e-10`; a symmetric triplet has `dt*/dy_k = 0`.
- Flags: a tie `(1, 3, 3, 1)`, a boundary maximum at either end, a chosen
  valley and a flat triplet are refused with the stated reasons.
- Seeded simulation (Monte Carlo and coverage, never expected values): on
  `10 - 0.5 (t - 3.7)^2` at `0, .., 8` with noise 0.05 and correlation
  `0.5^|i-j|`, first-order `u(t*) = 0.0387298`, `u(p*) = 0.0487035`; 20000
  draws give 0.0392187 and 0.0488195 and no change of the selected sample;
  with noise 0.4 the selected sample changes in 31.5 % of 20000 draws. Seeded
  95 % coverage over 3000 records: peak time 0.9493, peak value 0.9547,
  Simpson integral of `t^3 - 2t` (exact 960) 0.9567, binomial standard error
  0.0040.
