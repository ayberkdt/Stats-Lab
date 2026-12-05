# ADR-0240: Nonlinear forward models and correlated noise in the gain criterion, and level-dependent changeover costs

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.metrology.gain_estimators` (ADR-0169) scores a measurement-aware design
with a linear regression, independent noise and an optional shared offset,
and prices a run order with a fixed cost for every factor that changes level
(EQ-MEAS-DES-016). `measurement.design.bayesian.nonlinear` scores a nonlinear scalar model
but only with independent noise. Three parts of work package 12 stayed open:
a nonlinear forward model with correlated noise in the same criterion, a
general noise covariance beyond a shared offset, and changeover costs that
depend on the levels a factor moves between (heating costs more than cooling,
a change has a fixed part, a repeat at the same level needs a re-zeroing).

No source was read for this change. Every formula is either already in the
repository (EQ-MEAS-DES-001, EQ-MEAS-DES-012, EQ-MEAS-DES-016, EQ-DES-NOED-001
and EQ-DES-NOED-003) or derived here and checked by an independent route in
the tests.

## Decision

1. **A new module `measurement.design.metrology.nonlinear_gain` (layer 5)**, standard
   library only. It imports `measurement.design.optimal.classical`, `measurement.design.metrology.gain`,
   `measurement.design.metrology.gain_estimators` (for the cost record), `core` and
   `numerics.linalg`; no existing module is edited except the exports of
   `measurement/design/__init__.py`.
2. **General noise covariance** [EQ-MEAS-DES-050, EQ-MEAS-DES-051]. For
   `y = F theta + e`, `e ~ N(0, C)`, the gain is
   `1/2 ln det(I + S F' C^-1 F)`, evaluated through the Cholesky factor of
   `C` (`gaussian_information_gain_general_noise`). `correlated_noise_covariance`
   builds `C = D P D + s 1 1'` and `exact_correlated_design_gain` applies it to
   a `MeasurementAwareDesignProblem`.
3. **Nonlinear forward models** [EQ-MEAS-DES-052, EQ-MEAS-DES-053,
   EQ-MEAS-DES-054]. `linearized_correlated_gain` is the closed form of the
   tangent model at the prior mean; `laplace_correlated_gain` averages the
   local gain `1/2 ln det(I + S J' C^-1 J)` over prior draws;
   `nested_correlated_gain` is the nested Monte Carlo estimator with the
   Cholesky whitening of `C`. Each returns a `NonlinearGainEstimate` with the
   standard error and the declared bias. The Jacobian is analytic when given
   and a central difference otherwise. The names differ from the
   `measurement.design.bayesian.expected_gain` functions `linearized_information_gain` and
   `laplace_information_gain`, which stay exported unchanged.
4. **Level-dependent changeover costs** [EQ-MEAS-DES-055].
   `LevelChangeoverCosts` takes one function `c_k(from, to)` per factor
   (`RampCost` is one with a fixed part and separate rates for raising and
   lowering), a per-run cost, a setup cost and optional initial levels.
   `best_level_run_order` finds the cheapest order of the multiset of runs by
   dynamic programming over the vector of counts of each distinct point
   already run and the point run last. No metric property is used, so
   identical runs may be separated; the number of states is limited to
   100000. `level_run_order_cost` records an order and returns the
   `ChangeoverCostReport` of ADR-0169.

## Consequences

- A design for a curved model or with correlated runs can be scored and
  compared with a nested estimate in the same units as the linear criterion,
  and a design with a covariance that is not diagonal is no longer ranked as
  if its readings were independent.
- The linearized gain is evaluated at one point and the Laplace gain has no
  known sign of error; in the test model they miss the exact gain by +0.057
  and -0.004 nats. The nested estimator is biased upward and can be erratic
  for models whose predictions grow quickly in the parameters.
- The covariance is fixed: its dependence on the parameters is the topic of
  `measurement.design.information.covariance`. Nonlinear forward models are scored but not
  yet searched (no exchange search with them).
- The order search is exact but exponential in the number of distinct points
  (through the number of states); a larger design is refused, and the search
  of ADR-0169 for the fixed-cost model is unchanged.
- Not done: a gain with an unknown noise covariance, nonlinear forward
  models in the exchange and changeover search, whole-plot changeover costs,
  goal-oriented design for nonlinear or tail targets.

## Verification evidence

`tests/test_design_measurement_design_nonlinear.py` (FX-12-EIG-SCALAR,
FX-12-EIG-SHARED-OFFSET; other oracles are named without the `FX-` prefix):

- FX-12-EIG-SCALAR: one reading, prior variance 4, noise variance 1 gives
  0.8047189562 (within half a unit of the last digit) and equals
  `1/2 ln 5` at 1e-12.
- FX-12-EIG-SHARED-OFFSET: `C = I + 0.5 1 1'` with `F = 1`, prior variance 4,
  gives 0.6496414921, 0.9521187263 and 1.056482117 for 1, 5 and 20 readings
  (stored values within half a unit) and `1/2 ln(1 + 4 / (1/n + 0.5))` at
  1e-12.
- A full 5 by 5 covariance with ten distinct off-diagonal entries, a 5 by 3
  regression and a full prior equal the dense `1/2 [ln det(F S F' + C) -
  ln det C]` (own elimination, not the library) at 1e-12; two readings of one
  parameter with correlation -0.8, -0.2, 0, 0.5, 0.9 equal
  `1/2 ln(1 + 2 v / (r (1 + rho)))` at 1e-12; a second reading with
  correlation `1 - 1e-9` changes the gain by 2e-10 (single reading
  0.8047189562, pair 0.8047189564). For the identity correlation the problem
  adapter equals `exact_design_information_gain(...).physics_only` at 1e-12
  with offset variance 0 and 0.4; with an AR(1) correlation 0.6^|i-j| it
  equals the dense form at 1e-12.
- A model linear in the parameters with a 4 by 4 correlated covariance and
  offset: the dense gain is 2.186421254; the linearized estimate with the
  analytic Jacobian and the Laplace estimate (50 draws) differ from it by
  4.0e-15 each (Laplace standard error 0.0); with central differences of the
  default step 1e-5 the Laplace estimate differs by 2.6e-13 (standard error
  7.8e-13) and the linearized gain of step 1e-3 by 1.5e-14 (asserted at 1e-10). The nested estimate (400 draws, seed 11) is 2.9431
  for 20 inner draws and 2.2520 for 200 inner draws (standard error 0.0755) against
  2.1864: biased upward and within 3 standard errors plus 0.05 at 200.
- Independent noise, exponential decay `theta_0 exp(-theta_1 t)` with four
  times: the Laplace estimate (300 draws, step 1e-6, seed 5, 1.1997768736) and
  the nested estimate (60 draws, 25 inner, seed 9, 1.3056851398) equal
  `measurement.design.bayesian.nonlinear.laplace_eig` and `nested_monte_carlo_eig` with
  differences 0.0 and 0.0 (tolerance 1e-10). Central differences equal the
  analytic Jacobian within 1e-8, and the linearized gain equals a hand
  `1/2 ln det(I + S J' R^-1 J)` at 1e-12.
- One-parameter curved model `t x + 0.4 (t x)^2` at `x = 1, 2`, prior
  `N(0.5, 0.16)`, noise `0.3^2 [[1, 0.6], [0.6, 1]]`: the exact gain by
  Gauss-Hermite quadrature (20 nodes over the prior and each noise
  coordinate, 20 nodes for the evidence about the posterior mode) is 1.565256
  and moves by 1.2e-5 between 14 and 20 nodes; the expectation of the local
  Gauss-Newton gain is 1.561107. The linearized gain is 1.622163 (error
  +0.057), the Laplace estimate from 6000 draws at seed 3 is within 4 standard
  errors of 1.561107 and within 0.02 of the exact gain, and closer to it than
  the linearized gain. The nested estimate from 1200 draws at seed 5 is 1.7913
  (standard error 0.0934) with 50 inner draws and 1.5894 (standard error
  0.0280) with 200, within 3 standard errors of the exact gain at 200 and above
  it at 50.
- Run orders: the dynamic programme equals the least total cost over all
  distinct orders (own enumeration and own cost function) at 1e-12 for
  asymmetric ramp costs with initial levels (seven runs, four distinct
  points), for the order 0, 1, 2 under raising cost 5 and lowering cost 1
  (cheapest order descends, cost 2 against 10), and for 30 seeded random
  asymmetric non-metric cost tables of two factors with per-run costs, setup
  cost and, in a third of the cases, initial levels (3042 distinct orders in
  all, largest difference 7.1e-15; in 19 of the 30 cases the best order with
  identical runs adjacent costs more, by up to 6.09). A re-zeroing cost of 5 at
  a repeated level gives the order 0, 1, 0 at cost 2 against 6 grouped. A
  fixed cost per changed factor equals `measurement.design.metrology.gain_estimators.best_run_order`
  (total and changeover cost at 1e-12, equal numbers of changes). Invalid
  input and a design of 6 distinct points with 8 replicates each (531441
  states) are refused.
- `ruff check`, `ruff format` and `mypy --strict` pass on the module and the
  test; `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py` and `tests/test_api_reference.py` pass.
