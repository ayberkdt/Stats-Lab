# ADR-0311: Box-Jenkins identification by prediction error

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.arx` fits equation-error models, `measurement.armax` fits ARMAX
models (one denominator `A` shared by the transfer function and the noise)
and output-error models (white noise at the output), and
`measurement.output_error_order` selects the orders of the latter. A record
whose transfer function and noise have different dynamics, `y = q^-k B / F u
+ C / D e`, was not covered: ARMAX forces `F = D`, and an output-error fit
treats a coloured disturbance as white and loses the efficiency and the
covariance.

No source was read for this change. The Box-Jenkins structure, the
prediction-error method, and the criteria AIC, AICc and BIC are classical and
were not read: they are labelled so in the module and the equation records.
The recursion of the prediction error, its sensitivities, the start and the
use of the criteria on the prediction-error sum of squares are derived here
and checked by independent routes in the tests.

## Decision

1. **New module `measurement.box_jenkins` (layer 5)**, standard library only,
   reusing the output-error simulation, the QR conventions and the stability
   test of `measurement.armax` and the criteria of
   `measurement.output_error_order`. It changes no existing module; the
   public names are exported from `probstat.measurement`:
   - `box_jenkins_prediction_errors`: `e = (D / C) (y - q^-k B / F u)` from
     zero initial states, by recursion [EQ-MEAS-SIG-140];
   - `box_jenkins_sensitivities`: the Jacobian of the prediction error by
     filtering through `1 / C` [EQ-MEAS-SIG-141];
   - `box_jenkins_fit` and `BoxJenkinsFit`: Gauss-Newton with step halving
     on `sum e^2`, the covariance `s^2 (J^T J)^-1`, Student-t intervals,
     refusal of an unstable `F` or `D`, a non-minimum-phase `C`, a
     rank-deficient `J` and of non-convergence, and the start (output-error
     fit, `c = 0`, least-squares AR(nd) fit of its residual)
     [EQ-MEAS-SIG-142];
   - `select_box_jenkins_order`, `BoxJenkinsOrderSelection` and
     `BoxJenkinsCandidate`: AIC, AICc and BIC over a grid of `(nb, nc, nd,
     nf)` on a common sample with the conventions of the output-error
     selection [EQ-MEAS-SIG-143].
2. **Convergence rule.** The loop stops when the largest step component is at
   most `tolerance` or when a full step changed the criterion by a relative
   `1e-15` or less; the fit records which (`stopped_on`). The second rule was
   added after fits with `C` or `D` ended with steps of `1e-9` to `1e-7` and
   were refused by the first rule alone.
3. **ARMAX with `F = D` imposed is not provided.** The unconstrained fit on
   ARMAX data is checked instead.

## Consequences

- The estimate is a local minimizer found from the stated start; no claim of
  global optimality, consistency or asymptotic normality is made or proved
  here, and the Wald intervals are validated by one seeded coverage study
  only.
- The start can be refused (an unstable AR fit of the residual, or an
  unstable output-error start): a candidate of the order search is then listed
  in `failures`, and the caller can pass `initial`.
- Without `initial` the fit costs one output-error fit plus the loop; the
  runs of this work took 0.2 s (200 samples, four parameters) to 0.35 s (400
  samples, five parameters) per fit on the development machine.
- Not provided: ARMAX with `F = D` imposed, a delay search, innovations with
  non-zero initial states (the recursion starts from rest), a closed-loop
  record, state-space identification and a likelihood that accounts for the
  start-up transient.

## Verification evidence

`tests/test_box_jenkins.py` (no roadmap fixture; the oracles are named
without the `FX-` prefix):

- Hand recursion: `y = (1, 2, 3)`, `u = (1, 1, 1)`, `b = 0.5`, `c = 0.1`,
  `d = 0.2` give `e = (1, 1.6, 2.64)` at `1e-14`.
- Innovations: for 300 samples of `b = (1, 0.5)`, `f = -0.7`, `c = 0.5`,
  `d = -0.8` generated from rest by a simulator written in the test, the
  prediction errors at the true parameters equal the generating innovations to
  `1.4e-15`, `8.9e-16` and `1.4e-15` at delays 0, 1 and 3.
- Sensitivities: orders `(2, 2, 2, 2)` at a point away from the truth on 120
  samples, the Jacobian against central differences of step `1e-6` is
  `5.8e-10` apart on entries up to 3.556 (relative `1.6e-10`).
- Reduction: with `nc = nd = 0` the fit equals `output_error_fit` to `4.1e-13`
  (`discard = 0`) and `2.7e-13` (`discard = 10`) from the default start; from
  the displaced start `(0.6, 0.9, -0.3)` the loop takes 7 iterations and ends
  `2.5e-13` from the output-error estimate, with the covariance at relative
  `5.4e-13`.
- Independent oracle: for `nb = 1`, `nd = 1` the profile of the criterion in
  `d` minimized by golden section gives `d = -0.662899` (fit and oracle `4.2e-8`
  apart, sum of squares relative `7.6e-16`).
- Stationarity and covariance: orders `(2, 1, 1, 1)` on 300 samples, `J^T e` is
  `1.0e-9` of `||J|| ||e||`, the criterion is larger at every coordinate
  displacement of `1e-3`, and the covariance equals `s^2` times a dense inverse
  of `J^T J` at relative `2.7e-15`.
- ARMAX data: 700 samples of ARMAX(2, 2, 1), `a = (-1.2, 0.52)`; the
  unconstrained fit gives `f = (-1.1949, 0.5140)` and `d = (-1.1660, 0.4766)`,
  and all seven parameters lie within 1.04 standard errors of the truth.
- Refusals: zero orders, negative orders, unequal lengths, a short record, a
  start of the wrong length, an unstable `F`, an unstable `D`, a
  non-minimum-phase `C`, a zero input and `max_iter = 1`.
- Coverage: 50 seeded records of 150 samples (`b = 1`, `f = -0.7`, `c = 0.5`,
  `d = -0.6`, innovation standard deviation 0.5), 95 % Student-t intervals
  cover 0.96, 0.90, 0.94 and 0.94 of the four parameters; the test requires
  each within four Monte Carlo standard errors (0.031) of 0.95. The fits used `tolerance = 1e-7` and
  all 50 stopped on the step rule.
- Order selection: for `nc = nd = 0` the three criteria equal those of
  `select_output_error_order` (relative `3.6e-16`) and the selected orders
  agree; on one record of 300 samples generated with `(nb, nc, nd, nf) = (2, 1,
  1, 1)` and the grid `nb` 1..2, `nc`, `nd` 0..1, `nf = 1` AIC, AICc and BIC
  all select `(2, 1, 1, 1)`. This is one record, not a selection rate.
