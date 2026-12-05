# ADR-0315: Second-order moments of an interpolated attitude

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.frames.attitude_interpolation` propagates the small-angle errors of two
neighbouring samples to the spherical linear interpolation to first order
(ADR-0286), and `measurement.frames.attitude_squad` does the same for squad with a
window of four samples (ADR-0307). The error of the interpolated attitude is a
nonlinear function of the sample errors, so for errors that are not small the
first-order covariance is biased and the mean of the error is not zero. Work
package 02 of the measurement roadmap lists a second-order covariance of an
interpolated attitude as not started.

## Decision

1. **New module `measurement.frames.attitude_second_order` (layer 5)**, standard
   library only, which does not edit the two existing modules and reuses their
   Gaussian moment routine, the left Jacobian inverse, `rotation_vector_of` and
   `squad_attitude` (it rebuilds the interpolation from `rotation_vector_of`
   and `Quaternion.from_rotation_vector` and does not import `slerp`; the
   tests use `slerp`):
   - `interpolate_attitude_second_order` and `squad_attitude_second_order`
     returning a `SecondOrderAttitude` with the nominal quaternion, the Taylor
     polynomial of the error to degree three in the stacked sample errors, the
     Jacobian, the mean shift, the first-order and the second-order covariance
     and, as methods, the Hessians, the polynomial itself and the relative size
     of the second-order correction (`curvature_ratio`)
     [EQ-MEAS-TIME-110], [EQ-MEAS-TIME-111], [EQ-MEAS-TIME-112].
2. **Convention.** That of `SampledAttitude.error_in`: target-frame (left)
   errors give true samples `exp([theta_k]x) q_k` and the error `phi` of the
   interpolated attitude with `true = exp([phi]x) nominal`; source-frame
   (right) errors give `q_k exp([theta_k]x)` and `true = nominal
   exp([phi]x)`. Both are exact reductions to the target frame
   (`q exp([theta]x) = exp([R theta]x) q`, `phi_source = R(t)^T phi_target`),
   so the polynomial in the source frame is the one in the target frame
   composed with those linear maps. The errors are Gaussian rotation vectors
   with the joint covariance of the record; the sample times are exact.
3. **What is derived here.** The Taylor polynomial of the error map is built
   by truncated multivariate series (jets) of the quaternion exponential, by
   its entire series in `|c|^2`, and of the logarithm, by three corrections
   with the left Jacobian inverse at the constant part (each correction gains
   one degree) and near the identity by `2 v (1 - (w - 1) - |v|^2 / 3)`. The
   mean shift is `E[Q]` and the covariance to second order is `Cov(L) +
   Cov(Q) + Cov(L, C) + Cov(C, L)` for the parts of degree one, two and three,
   with the Gaussian fourth moments of Isserlis' theorem (the same rule and
   routine as ADR-0286). Squad is the same construction pushed through the
   control points and the three interpolations, which was cheap once the jets
   existed (1.4 to 1.6 s per evaluation of a four-sample window on the
   development machine, measured under load), so squad is included.
4. **What is classical and was not read.** The series of the exponential, the
   angle `2 atan(|v| / w)` of a unit quaternion with its series (equivalent to
   `log q = 2 acos(w) v / |v|`), the left Jacobian and its inverse
   (as in ADR-0286), Isserlis' theorem, the slerp and squad curves. Each is
   checked by a route that shares no code with the jets (finite differences of
   the exact map built from the library's own `slerp`, `squad` and
   `squad_control_point`, tensor Gauss-Hermite quadrature, simulation).
5. **Range.** The expansion is an asymptotic series in the error scale. The
   tests assert that the covariance of a simulation differs from the
   second-order one by more than 20 percent at the error scale 0.8 for a
   record with a relative rotation of 1.19 rad (root-mean-square standard
   deviation 0.89 rad). The measured values (not asserted) are in the
   verification evidence: at the scale factor 0.5 (root-mean-square standard
   deviation 0.56 rad, the factor of `scaled_lower`, not radians) a six-node
   Gauss-Hermite quadrature of the exact map gives a relative gap of 0.174
   (five nodes 0.172), so the 20 percent point lies between the scale factors
   0.5 and 0.6; the second-order mean is no better than zero at 0.5. The range depends
   on the relative angle between the samples and on the evaluation fraction
   and was measured for slerp only.
6. **Not provided.** Non-Gaussian or non-rotation-vector error laws, errors of
   the sample times, extrapolation, and a higher-order covariance (the
   neglected terms are of degree four for the mean and of degree six for the
   covariance). A guard against a relative angle near `pi` is not provided
   (see Consequences).

## Consequences

- The mean of the interpolated attitude error is not zero at second order
  (1.4e-6, 1.4e-4 and 1.2e-3 for the three scales below): a bias that the
  first-order result cannot see, of the order of the square of the error
  scale.
- At the largest scale of the table (root-mean-square standard deviation
  0.33 rad, relative rotation 1.19 rad) the second-order covariance has a
  relative error of 1.6e-3 against a quadrature of the exact map, the
  first-order covariance 1.9e-2.
- `curvature_ratio` measures the size of the second-order correction (2.0e-5,
  2.0e-3 and 1.8e-2 for the three scales below). It is not a diagnostic of
  range: it does not detect a relative angle of the samples near `pi`. For two
  samples 3.0 rad apart with errors of 0.1 rad it is 0.0018, while the trace
  of the covariance of the exact map is 1.63 against 0.030 for the polynomial
  (1500 antithetic pairs, a test documents this). The shorter-arc logarithm
  is discontinuous within a few standard deviations of `pi` and a local
  polynomial cannot know it. At 2.5 rad the gap was 0.054. Keep `pi` minus the
  relative angle well above a few standard deviations of the sample errors.
- A relative rotation of angle `pi` between two samples is refused (the
  logarithm on the shorter arc is not smooth there).
- Evaluating a squad window costs 1.4 to 1.6 s (jets of up to 12 variables);
  slerp costs about 0.1 s (both measured on the development machine).

## Verification evidence

`tests/test_measurement_attitude_second_order.py` (no roadmap fixture, so no
`FX-` identifier; numbers from the runs of this work package, scripts
`wp02n_numbers.py` and `wp02n_scan.py` for the figures that the tests only
bound):

- degree-one part against `interpolate_attitude` and `squad_attitude`, both
  frames: Jacobian difference at most 5.6e-16, relative covariance difference
  at most 9.2e-16; the nominal quaternions agree;
- errors about one common axis (the error map is linear): second-order
  covariance equals the first-order one (relative 0.0 for slerp, 1.7e-16 for
  squad), mean at most 9.0e-20; at a sample time all second derivatives are
  0.0 and the covariance is the sample covariance;
- second derivatives against central differences of the exact error map with
  a Richardson step: 1.3e-10 (slerp, target), 1.3e-10 (slerp, source), 7.6e-11
  and 7.4e-11 (two equal samples, zero relative rotation), 3.2e-10 (squad,
  target, every second entry of the 12 x 12 Hessians), 2.5e-10 (squad, source,
  every third entry); third derivatives along four random directions 2.6e-8,
  2.1e-8 (slerp target, source) and 1.0e-7 (squad, source); the remainder of
  the polynomial along one direction at 0.08, 0.04, 0.02 is 8.1e-8, 5.0e-9,
  3.1e-10 (ratios 16.2, 16.1, slerp) and 8.2e-7, 5.6e-8, 3.7e-9 (ratios 14.6,
  15.3, squad), asserted between 12 and 20;
- the moment routine against a four-node tensor Gauss-Hermite rule on the
  parts of degree one, two and three: mean 4.7e-15, covariance 2.1e-15
  relative;
- error scales 0.01, 0.1 and 0.3 (root-mean-square sample-error standard
  deviations 0.0111, 0.111 and 0.333 rad; slerp, target frame, relative
  rotation 1.19 rad, correlated 6 x 6 covariance, time 0.4), six-node
  Gauss-Hermite quadrature of the exact error map (script):

  | scale | covariance error, first order | covariance error, second order | mean error, first order | mean error, second order |
  |---|---|---|---|---|
  | 0.01 | 1.99e-5 | 6.0e-10 | 1.42e-6 | 2.4e-11 |
  | 0.1 | 1.99e-3 | 6.0e-6 | 1.42e-4 | 2.4e-7 |
  | 0.3 | 1.89e-2 | 1.6e-3 | 1.23e-3 | 6.3e-5 |

  (relative Frobenius error of the covariance; Euclidean norm of the mean
  error; the six-node and five-node covariances differ by 1.6e-4 at 0.3, so
  the last row is known to about that much). The test uses four nodes at scale
  0.3 and asserts first order above 1e-2, second order below 3e-3 and at
  least eight times smaller (measured 1.88e-2 and 1.54e-3);
- seeded Monte Carlo of the exact map (antithetic pairs, 1000 pairs, seeds
  20261203, 20261204 and 20261205 for the three scales, plain and with the first-order covariance as control variate):
  largest absolute z-score of the three means, nine covariance entries and
  nine entries of `Cov - J S J^T` for the second-order result 0.43, 1.22,
  1.42 (scale 0.01), 1.83, 2.14, 2.05 (0.1) and 0.46, 1.69, 1.72 (0.3), against
  3.37 and 13.9, 3.61 and 13.1, 3.65 and 13.3 for the first-order result
  (mean, `Cov - J S J^T`); source frame, scale 0.3, 1200 pairs, seed 99: 0.83
  and 1.38 against 3.38 and 13.7; squad, scale 0.2, 600 pairs, seed 99,
  target frame: 0.78 and 2.69 against 4.22 and 10.1. The tests assert below 4
  for the second-order result and, for the first-order result, above 3 (mean)
  and above 8 (`Cov - J S J^T`) and, at the scales 0.1 and 0.3, above five
  times the second-order z-score of `Cov - J S J^T`. The plain covariance alone cannot separate the
  two at these sample sizes (the relative Monte Carlo standard error is about
  2 percent while the correction is 0.002 to 0.018), which is why the control
  variate is used; the mean can, because the antithetic pairs remove the odd
  part;
- range scan (script, relative Frobenius gap between the Monte Carlo and the
  second-order covariance, 4000 pairs, seeds 5, 6, 7, relative standard error
  0.031 to 0.038): scale 0.3 (rms 0.33 rad) 0.030, 0.031, 0.026; scale 0.4
  (0.44) 0.092, 0.062, 0.058; scale 0.5 (0.56) 0.205, 0.197, 0.155; scale 0.6
  (0.67) 0.305, 0.306, 0.279; scale 0.7 (0.78) 0.349, 0.353, 0.343; scale 0.8
  (0.89) 0.358, 0.367, 0.366; from scale 0.4 to 0.8 the first-order gap is
  larger than the second-order one by 0.02 to 0.07 in every run, and at 0.3
  the two are not separated by the Monte Carlo error. The test at scale 0.8 (1500 pairs, seed 5) measures 0.350
  against the asserted 0.2. The deterministic reference at scale 0.5 (script
  `wp02n_fix_numbers.py`, tensor Gauss-Hermite of the exact map) is a
  relative covariance gap of 0.172 (five nodes) and 0.174 (six nodes) for the
  second-order result and 0.206 and 0.207 for the first-order result, and a
  mean error of 1.08e-2 and 1.46e-2 (second order) against 7.6e-3 and 1.13e-2
  (zero, first order): the mean is not improved at that scale;
- blind spot (test): two samples 3.0 rad apart, scale factor 0.1, time 0.5,
  1500 pairs, seed 3: `curvature_ratio` 0.0018, trace of the simulated
  covariance 1.63, of the polynomial 0.030 (asserted ratio above 10);
- squad of two samples against slerp: the polynomials differ by 1.3e-17
  (largest coefficient) and the covariances by 4.0e-19 relative;
- refusals: a time outside the record, a relative rotation of angle `pi`,
  a wrong number of stacked errors.

Test runs (this work package): `python -m pytest` under Python 3.12 passed 16
tests (23 sub-tests) and `python -m unittest` under Python 3.11 and 3.13 passed 16
tests; times in the hand-back message.
