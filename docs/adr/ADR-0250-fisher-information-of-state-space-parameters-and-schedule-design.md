# ADR-0250: Fisher information of parameters in the transition or covariance of a state-space model

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.metrology.joint_calibration` gives the stacked Fisher information of a
linear-Gaussian state-space model whose unknowns enter the mean only (the
initial state and a shared offset); the transition, the process covariance and
the noise covariance are known there. `measurement.design.information.covariance` gives the
Gaussian information with a covariance that depends on the parameters, but it
needs the stacked covariance of all readings and its derivatives, which grow
with the square of the record length. The information of parameters that sit in
`F`, `Q` or `R` of a state-space model, and a design choice (reading times or a
sensor) based on it, were not available.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests; the Kalman, information-matrix and
optimal-design references in the references file are named as general
references only.

## Decision

1. **A new module `inverse.filtering.state_space_information` (layer 6)**, standard
   library only. It sits in `inverse.filtering` because it uses the Kalman filter, and
   it imports the information criteria of `measurement.design` (layer 5), which the layer
   rule allows. It changes no existing module. The new public names are
   exported from `uncertis.inverse.filtering`:
   - `StateSpaceParameterModel`: `F(theta)`, `Q(theta)` and `R(theta)` as
     functions, with exact derivatives when given and central differences
     otherwise, a known `H`, `m_0` and `P_0`;
     - `information(theta, steps, observed)`: the exact information from the
       differentiated covariance recursion [EQ-MEAS-DES-060] and the
       second moment of the derivative of the predicted mean
       [EQ-MEAS-DES-062], summed over the steps with a reading
       [EQ-MEAS-DES-061];
     - `score` and `log_likelihood` of one record [EQ-MEAS-DES-063], and
       `simulate` for seeded records;
   - `sampling_schedules`, `StateSpaceDesign` and
     `rank_state_space_designs`: every choice of reading times, or a set of
     candidate sensors (each with its own `H`), ranked by the D criterion
     `ln det I` and the A criterion `tr(I^-1)` [EQ-MEAS-DES-064].
2. **A reading time is a step with a measurement update; the other steps
   only predict.** A schedule is the set of one-based steps with a reading.
3. **`H`, `m_0` and `P_0` carry no parameter.** A parameter that enters `H`
   is handled by comparing candidate sensors; a parameter in the prior is not
   supported.
4. **The information is evaluated at one parameter value** and is local.

## Consequences

- The cost is `T` steps of dense products of size `n (2 + p)`, with no
  stacked covariance, so it scales with the record length linearly. The tests
  use `n <= 2`, `p <= 4` and `T <= 6`; no larger case was timed.
- The first-order information is the exact Gaussian information of the model,
  not an asymptotic bound; the design is nevertheless local in `theta`, and
  the D and A criteria can pick different schedules (below).
- Central-difference derivatives of `F`, `Q`, `R` reproduce the exact ones in
  the information to 2.8e-11 relative in the example, not to machine
  precision.
- The score uses the filter at the supplied `theta`; a record whose
  parameters are far from `theta` is not a check of the information.
- The ranking enumerates the candidates it is given; `sampling_schedules`
  refuses more than 20000 schedules. No greedy or exchange search is
  provided.
- A nonlinear model, a parameter in `H`, `m_0` or `P_0`, and a control input
  are not covered.

## Verification evidence

`tests/test_state_space_information.py` (16 tests, about 15 s). No roadmap
fixture covers this package, so no `FX-` identifier is used; the oracles are
named in the test module.

- Dense stacked information, built from matrix powers and the product rule
  and passed to `measurement.design.gaussian_fisher_information`: relative difference
  3.9e-16 (scalar model, `theta = (0.8, 0.5, 0.3)`, five readings), 1.9e-16
  (readings at steps 2, 3, 6 of 6), 4.3e-16 (two states, two readings per
  step, four parameters) and 1.4e-16 (readings at steps 1 and 3 of 4); the
  limit in the tests is 1e-10.
- One reading, scalar model: `I_qq = I_qr = I_rr = 1 / (2 S^2)` and the
  transition entry `m_0^2 / S + 1/2 (2 a p_0 / S)^2`, 1e-12.
- Central differences of the log-likelihood against the score, four
  parameters, step 1e-5: largest absolute gap 1.5e-9 (limit 1e-6).
- Central-difference against exact derivatives of `F`, `Q`, `R`: relative
  gap 2.8e-11 (limit 1e-6).
- Score by seeded simulation, 2500 records, readings at steps 1, 2, 4, 5:
  means within 1.6 standard errors of zero, the six covariance entries
  within 1.6 standard errors of the information (limit four), with
  standard errors from the sample of products.
- Ranking of the 20 schedules of three readings among six steps against the
  dense route: identical order in both criteria, values within 1e-9. D-optimal
  is `(4, 5, 6)` with `ln det I = 2.0141`; A-optimal is `(1, 5, 6)` with
  `tr(I^-1) = 5.3891`; the worst by D is `(1, 3, 6)` with 0.848. Four
  candidate sensors of the two-state model rank as in the dense route.
- A single reading cannot identify three parameters: `D = -inf`,
  `A = inf`, and the design ranks last.
