# ADR-0318: State-space identification by prediction error and order selection

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.dynamics.armax` fits ARMAX and output-error models, `measurement.dynamics.box_jenkins`
fits Box-Jenkins models and `measurement.dynamics.output_error_order` selects the
orders of output-error models. A linear time-invariant model in state-space
form (innovations form `x+ = A x + B u + K e`, `y = C x + D u + e`) was not
covered: `measurement.dynamics.arx` and the ARMAX module both state that state-space
identification is not provided.

No source was read for this change. The innovations form, the observable
canonical form and its identifiability, the prediction-error method and the
criteria AIC, AICc and BIC are classical and were not read: the module and the
equation records say so. The ARMAX map of the canonical form, the predictor,
its sensitivities, the start and the use of the criteria are derived here and
checked by independent routes in the tests.

## Decision

1. **New module `measurement.dynamics.state_space_id` (layer 5)**, standard library
   only, reusing the checks, intervals and rank test of `measurement.dynamics.armax`,
   the ARX fit as a start, the criteria of `measurement.dynamics.output_error_order`
   and the stability test of `measurement.signal.signal`. It changes no existing
   module; the public names are exported from `uncertis.measurement`:
   - `canonical_state_space`, `state_space_to_armax`, `armax_to_state_space`,
     `state_space_predictor_stable`: the observer canonical form (first column
     of `A` equal to `-a`, ones on the superdiagonal, `C = (1, 0, .., 0)`),
     its ARMAX map `b_0 = D`, `b_i = B_i + D a_i`, `c_i = a_i + K_i` and the
     stability test of `A - K C` [EQ-MEAS-SIG-150];
   - `state_space_prediction_errors`: the steady-state predictor from a zero
     state; an unstable predictor is refused [EQ-MEAS-SIG-151];
   - `state_space_sensitivities`: the Jacobian by three scalar filters through
     `1 / Cn(q)` [EQ-MEAS-SIG-152];
   - `state_space_fit` and `StateSpaceFit`: Gauss-Newton with step halving,
     the covariance `s^2 (J^T J)^-1`, Student-t intervals and the refusals
     [EQ-MEAS-SIG-153];
   - `select_state_space_order`, `StateSpaceOrderSelection` and
     `StateSpaceCandidate`: AIC, AICc and BIC over `n = n_min .. n_max` on a
     common sample [EQ-MEAS-SIG-154].
2. **Parametrization and identifiability.** The observer canonical form with
   scalar output has `3 n` free parameters `(a, B, K)` (plus `D`). Every
   observable pair is similar to it, `a` is the characteristic polynomial of
   `A` and `B`, `K` follow from the Markov parameters (classical, not read;
   checked numerically on one random 3 x 3 system, not proved). A common factor
   of `A(q)`, `Bn(q)` and `Cn(q)` makes the Jacobian rank deficient, which the
   fit refuses at the estimate. The Kalman gain is a free parameter, so no
   Riccati equation is solved.
3. **Admissibility.** The predictor `A - K C` must be stable at the start and
   at every accepted iterate (its characteristic polynomial is `z^n + sum
   c_i z^(n-i)` with `c = a + K`, tested by the Schur-Cohn recursion); `A`
   itself may be unstable. An unstable predictor is refused, never evaluated,
   up to rounding (the Schur-Cohn test acts on floating-point coefficients).
4. **Acceptance and convergence** follow `measurement.dynamics.box_jenkins`: a step is
   accepted when the criterion does not increase (no relative slack). Unlike
   the first version of both modules, convergence is tested on the full,
   undamped Gauss-Newton step (largest component at most `tolerance`), not on
   the halved step: when the stability test cuts the step to at most
   `tolerance` while the full step is larger, the iterate is on the stability
   boundary, is not stationary and has no valid covariance, and the fit is
   refused with a message that says so (found by review: seeds 106 and 117 of
   the order-3 candidates below returned a fit with a relative score of about
   `2e-2`). The same rule is applied to `measurement.dynamics.box_jenkins`, whose
   earlier rule returned a fit with a relative score of 0.119 for seed 23,
   orders `(1, 1, 2, 1)`. A second stopping case was added after the
   continuous-integration runs on Linux: when the decrease predicted by the
   linearization, `||J delta||^2`, is at most `16 eps` times the criterion and
   the line search ends on a step too small to change the parameters in
   floating point (or finds no decrease down to `2^-30`), the iterate is
   stationary to
   rounding and the fit converges with the full step as `last_change`. Any
   accepted step that moves the parameters is still taken and the iteration
   goes on, so the Windows results are unchanged. On Linux the order-2 fit of seed 106
   stalled with a full step of 8.2e-10 (predicted relative decrease 9e-19) and
   the Box-Jenkins candidate `(2, 1, 0, 1)` with 4.7e-9, both repeating the
   same step until `max_iter`, while on Windows the steps fell below `1e-10`.
5. **Step by normal equations.** The step solves `J^T J delta = -J^T e` by
   Cholesky and falls back to the Householder QR of `J` when `J^T J` is not
   positive definite in floating point; the rank test and the covariance at the
   final estimate always use the QR. This is a speed choice (measured on the
   `400 x 6` Jacobian of record 101 at its estimate, mean of 20 calls: 2.3 ms
   for the normal-equation step, 15.5 ms for the QR step, 2.5 ms for the
   filtering that produces the Jacobian); the accepted iterates are protected
   by the halving, and the stationarity test below checks the estimate against
   an independent score.
6. **Not provided:** subspace methods (N4SID, MOESP, CVA), multivariable
   input or output, other canonical forms, a delay search, non-zero initial
   states, closed-loop records, a refusal of unstable `A`, and any proof of
   consistency or asymptotic normality.

## Consequences

- The estimate is a local minimizer from the ARX start. An order above the
  true one is expected to be poorly conditioned: in the order-selection study
  the order-3 candidate was fitted on 38 of 40 records and refused on the
  stability boundary on two (seeds 106 and 117).
- The ARX start can itself be refused (for example a single-sinusoid input and
  `n = 3`); the message says that the start came from the ARX fit and asks for
  `initial`.
- At the default `tolerance = 1e-10` and `max_iter = 100` a too-small order
  often does not converge and is listed in `failures` rather than scored (the
  reviewer saw 6 of 12 order-1 fits on seeds 100 to 111 unconverged in 150
  iterations); pass a looser `tolerance` or a larger `max_iter`.
- A misspecified (too small) order can converge slowly: two of the 40 order-1
  fits (seeds 112 and 117) were refused for not converging in 150 iterations
  and are listed in `failures`.
- One fit of 400 samples took 0.12 s for `n = 2` (17 iterations) on the
  development machine; a selection over `n = 1 .. 3` at `tolerance = 1e-4`,
  `max_iter = 150` took 3.7 s for 12 records and 18.5 s for 40.
- Not provided: the items of decision 6.

## Verification evidence

`tests/test_state_space_id.py` (no roadmap fixture; the oracles are named
without the `FX-` prefix):

- `layout`: hand matrices equal exactly; `det(z I - (A - K C))` from the
  dense LU equals `z^3 + c_1 z^2 + c_2 z + c_3` at relative `1.6e-16` for six
  values of `z`; the stability decision equals the roots of the quadratic on
  400 seeded pairs.
- `armax-map`: impulse responses of the state space equal the power series of
  `Bn / A` and `Cn / A` (14 lags, four models) at absolute `2.2e-16`; the
  inverse map reproduces the parameters to `2.8e-17`.
- `identifiability`: one random 3 x 3 system (seed 21): the convolution
  of `a` with the Markov parameters vanishes beyond `i = n` (largest `1.2e-17`)
  and the canonical model reproduces 10 Markov parameters of `B` and of `K` at
  relative `2.8e-17`.
- `armax-recursion`: six models, 150 samples: errors equal an ARMAX recursion,
  `box_jenkins_prediction_errors` with `F = D = A` and a dense-matrix predictor
  at relative `3.3e-16`, `4.3e-16` and `2.5e-16`.
- `innovations`: 300 samples from a dense simulator (`n = 2`, `D = 0.7`): the
  errors at the true parameters equal the innovations to `2.1e-15`.
- `sensitivities`: the scalar-filter Jacobian equals a state-space recursion
  written in the test at relative `1.8e-16` (`n = 2` with `D`) and `2.0e-16`
  (`n = 3`), and central differences of step `1e-6` at relative `1.1e-10` and
  `1.4e-10`.
- `n1-armax` (check 1): `n = 1`, `D = 0`, 300 samples: the fit (12
  iterations) and an independent ARMAX(1, 1, 1) minimization with
  central-difference Jacobians (16 iterations, started elsewhere) agree on the
  mapped parameters within `5.9e-11`, on the sum of squares (73.6445), on the
  fitted predictions within `1.4e-10`; the fitted errors equal the
  `box_jenkins` recursion with `F = D = A` at `7.8e-16`; the mapped covariance
  equals `s^2 (J^T J)^-1` of the ARMAX Jacobian at relative `1.7e-10`. The
  extended-least-squares `armax_fit` is a different estimator (largest
  parameter difference `0.0152` here) and is not asserted equal.
- `stationarity`: `n = 2`, seed 101: 17 iterations, `J^T e` is `3.2e-12` of
  `||J|| ||e||`, the criterion is larger at all 12 displacements of `1e-3`
  (smallest increase `1.14e-4` on `105.578`), the covariance equals `s^2` times
  a dense inverse at relative `8.4e-15`; with `D = 0.7` and `discard = 10` the
  seven estimates lie within `1.07` standard errors of the truth.
- `wald-study` (check 2): 40 seeded records of 400 samples of the second-order
  model (`tolerance = 1e-7`): all six estimates within 4 reported standard
  errors in 40 of 40 records (largest `3.21`), coverage of the 95 % intervals
  `0.95`, `0.90`, `0.925`, `0.925`, `1.0`, `0.975` (the test requires only the lower
  side, at least 0.95 minus four Monte Carlo errors `0.034`, because the upper
  side exceeds 1 and cannot fail), spread over root mean square
  reported standard error `0.991`, `1.096`, `0.970`, `1.098`, `0.888`, `1.011`
  (required in `[0.6, 1.4]`, two-sided; with all reported errors multiplied by
  1.5 the ratios would be `0.661`, `0.730`, `0.646`, `0.732`, `0.592`, `0.674`,
  so a factor of 1.5 is detected on these seeds only through the fifth
  parameter, and a factor above about 1.67 too large or 1.4 too small is
  detected in expectation).
- `selection-study` (check 3): grid `n = 1 .. 3` (a candidate above the true
  order 2). On all 40 records (`tolerance = 1e-4`, `max_iter = 150`; the test
  runs the first 12 for time): BIC selects `n = 2` in 40 of 40, AIC and AICc in
  35 of 40 (the other 5 select `n = 3`), none selects `n = 1`, the order-3
  candidate was fitted on 38 of 40 records (refused on the stability boundary
  on seeds 106 and 117) and two order-1 fits (seeds 112 and 117) were refused
  for non-convergence. In the 12 records of the test all three criteria select
  `n = 2` in 12 of 12, the order-3 candidate is fitted on 11 (refused on seed
  106), every fitted candidate has a relative score below `1e-3` (largest
  `1.3e-4`) and `RSS(3) / RSS(2) - 1` lies between `-0.0149` and `-0.00047`. The criteria are recomputed from the residuals at relative
  `1e-12`.
- `refusals` (check 4): an unstable predictor (`c = -1.5`) is refused by the
  errors, the sensitivities and a fit start; `c = -1` is refused as a start;
  a bool, non-integer, negative or non-finite order, `discard`, `max_iter` or
  tolerance, unequal lengths, a short record, a zero input, a start of the
  wrong length and one iteration (not converged) are refused.
- Mutations that the tests catch (each applied to the module, the tests run,
  the module restored): a flipped sign of the `K` columns, `c = a - K` in the
  map, a missing `a_i` term in the `D` column, and reported standard errors
  scaled by 1.5 or by 0.6 (the last two by the Wald study).
- `boundary`: seed 106 fitted with `n = 3` is refused with a message that names
  the stability boundary, the selection lists order 3 in `failures` with that
  message, and the order-2 fit of the same record has a relative score below
  `1e-9`. `measurement.dynamics.box_jenkins` has the same test (seed 23, 200 samples,
  orders `(1, 1, 2, 1)`, `tolerance = 1e-8`), where the earlier rule returned a
  fit with a root of `D` at modulus `0.9999999996` and a relative score of
  0.119.
- A refused ARX start (single-sinusoid input, `n = 3`) names the ARX fit and
  asks for `initial`.
