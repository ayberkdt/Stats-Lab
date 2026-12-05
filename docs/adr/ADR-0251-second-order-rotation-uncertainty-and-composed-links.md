# ADR-0251: Second-order uncertainty of rotated vectors and of chains of uncertain frame links

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.frames.rotations.rotate_with_attitude_uncertainty` gives the covariance
of a rotated vector to first order in the angle errors, `[y]x S [y]x^T`. It
is accurate while the angle standard deviations are small, it does not move the
mean, and it cannot compose several links, each with an uncertain rotation
and an uncertain translation, with errors that are correlated between links.
The size of the first-order error was not reported.

No source was read for this change. Every formula is derived here from the
Taylor series of the matrix exponential of a skew matrix and the Gaussian
moments of order two and four, and checked by independent routes in the tests.

## Decision

1. **A new module `measurement.frames.rotation_uncertainty` (layer 5)**, standard
   library only, with no change to an existing module. New public names are
   exported from `uncertis.measurement`:
   - `rotate_with_attitude_uncertainty_second_order`: a closed form for one
     rotation with a Gaussian small-angle error in the target or the source
     frame, optionally with a vector covariance. The mean shifts by
     `(S - tr(S) I) y / 2` [EQ-MEAS-TIME-050]; the covariance gains the terms
     of degree four from the quadratic and the cubic term of the rotation
     [EQ-MEAS-TIME-051].
   - `UncertainLink` and `propagate_through_links`: a rotation followed by a
     translation, each with an error, composed along a chain, with a
     covariance per link (independent links) or one joint covariance
     (correlated links) [EQ-MEAS-TIME-052]. The output is expanded as a
     polynomial of degree three in the errors and the Gaussian moments are
     taken exactly [EQ-MEAS-TIME-053]; `order=1` keeps the first-order
     covariance and the nominal mean.
   - `PropagatedPoint`: the mean, the covariance, the first-order covariance,
     the nominal value, the mean shift and the correction of the covariance,
     with its relative size, so the error of the first-order result is
     reported with every result.
2. **The order is counted in all small errors together** (angles, translation
   errors and the error of the point): the mean to degree two and the
   covariance to degree four. The cubic term of the rotation is needed
   because its covariance with the linear term is of the same degree as the
   covariance of the quadratic term.
3. **The angle error is an additive rotation vector `theta` with
   `exp([theta]x)`**, in the target frame (default) or the source frame of
   each link. The two conventions are the same distribution under
   `S_target = R S_source R^T`.
4. **Gaussian errors only.** A non-Gaussian error needs its own moments of
   order three and four and is not supported.

## Consequences

- The result is not a bound. It is the exact mean and covariance of the
  truncated expansion; the neglected terms are of degree six in the
  covariance and four in the mean. For angle standard deviations near 0.2
  rad the covariance correction is 3 to 15 percent of the first-order
  covariance in the test cases, and the second-order covariance error is
  smaller than the first-order error by a factor 9 to 130 (below).
- The truncation is not safe for large angles. For the two-link test chain with the
  angle variances multiplied by 2 the second-order result was 5.0 standard
  errors from a simulation of 20000 chains, while the multipliers 0.5 and 1
  gave at most 1.5; use the quadrature route of the tests or a
  simulation when the angle standard deviations approach 0.5 rad.
- The cost of a chain depends on the number of errors with a positive
  variance. The test chains have at most 15 errors and run in well under a
  second; no chain of more than three links was timed.
- A covariance may be singular. A joint covariance must be given for all
  `6 n` link parameters or none; a mixture of per-link and joint covariances
  is refused.
- The nominal rotation of a link is a `FrameRotation`; a reflection is not a
  rotation and the error model does not apply to it.

## Verification evidence

`tests/test_measurement_rotation_uncertainty.py` (17 tests). No roadmap
fixture covers this package, so no `FX-` identifier is used; the oracles are
named in the test module.

- First order equals `rotate_with_attitude_uncertainty` in both conventions,
  with and without a vector covariance: largest difference below 1e-13; a
  chain of one link at order one equals it to 1e-13.
- Isotropic angle covariance `s^2 I`: mean `(1 - s^2) y`, relative 1e-12.
- Gauss-Hermite quadrature of the exact rotation (Rodrigues' formula) has
  converged: five against seven nodes differ by 1.7e-9 in the covariance,
  seven against nine by 9.9e-14 in the covariance and 1.3e-15 in the mean.
- One rotation, nine-node quadrature: covariance error 2.94e-3 (first order)
  and 9.2e-5 (second order); mean error 4.1e-2 and 5.7e-4; halving the angles
  gives error ratios 15.6 and 62.9 for the covariance (4 and 6 powers) and
  3.96 and 15.9 for the mean shift and the second-order mean error. With a
  vector covariance, target frame: covariance errors 3.2e-3 and 9.6e-5, mean
  errors 4.1e-2 and 5.7e-4; source frame: 4.1e-3 and 1.4e-4, 5.0e-2 and
  7.3e-4.
- Conventions: `exp([t]x) R` with `S` and `R exp([R^T t]x)` with
  `R^T S R` agree to 1e-14.
- Seeded simulation, one rotation (8000 draws, angle covariance twice the
  test matrix, correction 10.7 percent): largest absolute z-score of mean
  and covariance entries 1.8 at second order and 52.8 at first order.
- Chains: nominal value equals the `FrameGraph` composition plus the rotated
  translation to 1e-14; translation-only error adds `S_tau` exactly (1e-14)
  with no mean shift; a chain of one link equals the closed form to 1e-13.
  Two links with a correlated rank-four covariance of all twelve link errors
  against seven-node quadrature: mean error 0.083 to 0.0041 (target) and
  0.063 to 0.0030 (source), covariance error 0.0216 to 0.0024 and 0.0247 to
  0.0025. Three independent links, nine-node quadrature: covariance error
  1.06e-3 to 2.2e-5, mean error 0.0191 to 1.4e-4. Two independent links with
  translation errors, angle-translation correlation and a vector covariance,
  8000 simulated chains: largest absolute z-score 2.1 (second order) and
  24.1 (first order).
- Refusals: no links, broken chain, a point outside the first frame, order or
  error frame not recognised, a joint covariance with per-link covariances or
  of the wrong size, a translation or covariance of the wrong shape, an
  asymmetric or negative covariance, a vector of dimension two.
