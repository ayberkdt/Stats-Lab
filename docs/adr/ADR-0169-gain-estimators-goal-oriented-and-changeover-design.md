# ADR-0169: Gain estimators for measurement-aware designs, goal-oriented design and changeover costs

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.design.bayesian.expected_gain` and `measurement.design.bayesian.nonlinear` hold nested Monte Carlo,
contrastive and Laplace estimators of the expected information gain, and
`measurement.design.metrology.gain` and `measurement.design.metrology.budgeted_sequential` hold the
measurement-aware problem (candidates, a basis, a condition-dependent noise
variance) with closed-form gains that include a shared offset. The two sets
were not connected: no estimator scored a design of the measurement-aware
problem, the offset was not available as a nuisance to marginalize, and the
bias of the nested estimator was not studied against the inner sample size.
Work package 12 also asks for goal-oriented criteria (uncertainty in a
declared mission quantity rather than in all parameters) and for execution
constraints such as setup and changeover cost with the run order part of the
design.

## Decision

1. **New module `measurement.design.metrology.gain_estimators` (layer 5), standard library
   only.** It imports `measurement.design.optimal.classical`, `measurement.design.bayesian.expected_gain`,
   `measurement.design.metrology.gain`, `measurement.design.metrology.budgeted_sequential`,
   `measurement.design.bayesian.nonlinear`, `core` and `numerics.linalg`; no upward
   dependency and no change to the existing modules.
2. **Adapters to the existing estimators** [EQ-MEAS-DES-012]. A design is a
   list of runs (repeats allowed) with the problem's noise variance, a
   Gaussian prior on the basis coefficients and a shared offset variance. The
   joint objective appends the offset to the parameters of a
   `NonlinearExperimentModel`; the physics-only objective whitens the data
   with the Cholesky factor of `R + s 1 1'`, which marginalizes the offset
   exactly because the expected information gain is invariant under an
   invertible linear map of the data. Run `i` is the design point `i` of the
   existing estimator. Each estimate (`DesignGainEstimate`) carries the
   standard error, the declared bias direction of the estimator (nested
   upward, contrastive downward, Laplace an approximation that is exact for a
   linear model) and the closed form of the same objective from
   `exact_design_information_gain`, which uses `nuisance_information_gain`
   and `linear_gaussian_information_gain`.
3. **Inner-budget study** [EQ-MEAS-DES-013]. `inner_budget_study` repeats the
   nested estimator with common random numbers across the inner sizes and
   reports, per size, the mean, the standard error over replications, the
   bias against the closed form and the cost.
4. **Goal-oriented design** [EQ-MEAS-DES-014, EQ-MEAS-DES-015]. For a
   quantity of interest `c' theta` the criterion is the posterior variance
   `c' (S^-1 + F' C^-1 F)^-1 c` with the offset marginalized by the
   Sherman-Morrison form (flat prior allowed). `goal_oriented_exchange_design`
   minimizes it by best-improvement exchange over the candidate grid (greedy
   start, optional seeded restarts) and returns, with the same search on
   `log det` of the posterior precision, the D design, the variance ratio and
   the D-efficiency of the goal-oriented design.
5. **Setup and changeover costs** [EQ-MEAS-DES-016, EQ-MEAS-DES-017].
   `ChangeoverCosts` has a setup cost, a cost per run and a cost per factor
   whose level changes between consecutive runs (optionally charged against
   known initial levels). The cheapest order of a multiset of runs groups
   identical runs and orders the distinct points by an exact subset dynamic
   program for the shortest open path (at most 14 distinct points).
   `changeover_exchange_design` maximizes `log det(M / n) - tradeoff * cost`
   under an optional budget with the run order part of the answer, and
   `enumerate_changeover_design` scores every design of the same size as an
   optimality check on a tiny grid.
6. **Ranking in the searches.** A score is a tier and a value. A feasible
   nonsingular design ranks above a singular one (ranked by a ridged value)
   and above an infeasible one (ranked by its cost), so the searches can
   start from a singular or over-budget design and tie handling is
   deterministic (the first improvement by candidate order).
7. **No new claim of optimality.** The exchange searches are local. The
   tests compare them with full enumeration on tiny grids; the module makes
   no greedy guarantee, and a flat-prior criterion returns infinity for a
   singular information matrix instead of using a generalized inverse.
8. **Reference.** One new key, `REF-ATTIA-ALEXANDERIAN-SAIBABA-2018`
   (goal-oriented design for linear Bayesian inverse problems), recorded as
   matched against its Crossref record and compared with the abstract only;
   the paper was not read, and the criterion is derived here.

## Consequences

- Nonlinear measurement models (a forward model that is not linear in the
  parameters, an offset that enters nonlinearly, correlated noise other than
  a shared offset) are not adapted: the adapters are for the linear-Gaussian
  problem type, where every estimate has a closed form to check against.
  Goal-oriented design for a nonlinear quantity of interest, tail or event
  targets and the MCMC estimators remain open in work package 12.
- The changeover cost depends only on which factors change; costs that
  depend on the size of a level change, whole-plot and block restrictions
  (work package 07) and time-dependent drift are not modelled. The exact path
  search limits a design to 14 distinct points.
- The joint objective credits information about the offset; it is provided
  for comparison, and the physics-only objective is the default.
- A budget that pays only for a singular design returns that design with
  `log_det = -inf` instead of refusing, so the caller sees what the budget
  buys.

## Verification evidence

`tests/test_design_measurement_design_eig.py`, with fixture IDs in the test
names:

- FX-12-EIG-SCALAR: the closed form 0.8047189562 (prior variance 4, noise
  variance 1) at relative 1e-12; nested 0.8521 (MCSE 0.0352, declared
  upward), contrastive 0.8189 (0.0331, downward) and Laplace 0.8047 (exact
  for the linear model) for 600 outer samples, inner 60, seed 3; each within
  four standard errors of the closed form.
- FX-12-EIG-SHARED-OFFSET: physics-only 0.6496414921, 0.9521187263 and
  1.056482117 for 1, 5 and 20 readings (prior variance 4, noise variance 1,
  offset variance 0.5) at half a unit of the stored digit, equal to
  `shared_offset_information_gain`; limit 1.098612289; the joint gain equals
  `shared_offset_joint_information_gain` at 1e-12 (1.5785 for five
  readings); for five readings the nested estimates are 1.0718 (MCSE 0.0677)
  physics-only and 1.7977 (0.1241) joint, the contrastive 1.0272 and 1.6176,
  all within four standard errors; the Laplace route gives 1.056482117 for
  twenty readings.
- Condition-dependent noise with a shared offset: the physics-only gain equals
  `1/2 (log det(F S F' + C) - log det C)` and the joint gain the same
  expression for `(theta, b)` with independent noise, both at 1e-12, and the
  Laplace estimate within 1e-8.
- Inner-budget study (five readings, offset 0.5, 100 outer samples, 12
  replications, seed 7): bias 4.836, 0.870, 0.184 and 0.056 for inner sizes
  1, 4, 16 and 64 (MCSE 0.255, 0.055, 0.037, 0.025), upward and falling, with
  a four-fold inner budget cutting the bias between two and twelve times;
  the same seed reproduces an estimate and another seed does not.
- FX-12-COPT-CALIBRATION: with a flat prior and `c = (1, 0.6)` on a straight
  line, ten runs split 5 and 5 give variance factor 1.36 and the split 2 and
  8 (masses 0.2 and 0.8) give 1.0, at relative 1e-12 against
  `(1 - 2 m1 x0 + x0^2) / (1 - m1^2)`; the exchange design for ten runs
  reaches factor 1.0 and, with the same search on the D criterion, returns
  the 5 and 5 design, a variance ratio 1.36 and a D-efficiency 0.5657
  (equal to the square root of the determinant ratio); for five runs the
  exchange equals full enumeration over 3003 designs (factor 1.0, counts 1
  and 4).
- Goal-oriented design on quadratic regression (five points, six runs,
  prediction at 0.6): the exchange design has counts 1, 4, 1 at -1, 0.5, 1
  with variance 0.2078 against 0.3272 for the D design (2, 2, 2 at -1, 0, 1),
  equal to enumeration; with a proper prior and an offset the exchange equals
  enumeration for four runs; the variance with offset and prior equals the
  `theta` block of the joint posterior covariance of `(theta, b)` at 1e-12;
  a flat prior and a one-point design give infinity.
- Changeover costs: the cost record of a given order (setup 2, runs 17,
  changeovers 12, level changes 2 and 2) is checked by hand; the dynamic
  program equals the minimum over all 720 permutations of six runs, with and
  without initial levels; on a six-candidate grid with factor costs 6 and 1
  the exchange design equals full enumeration (462 designs) for five
  budget and trade-off settings; the unconstrained design costs 15 (level
  changes 2 and 3), a budget of 14 gives cost 14 and a `log det` lower by
  0.4055, equal to the enumerated optimum; seeded restarts reproduce; a
  budget below the cheapest runs is refused and a budget that pays only for
  a singular design returns `log_det = -inf`.

References: [REF-LINDLEY-1956], [REF-RYAN-2003], [REF-RAINFORTH-ETAL-2018],
[REF-HUAN-MARZOUK-2013], [REF-FOSTER-ETAL-2020],
[REF-CHALONER-VERDINELLI-1995], [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018],
[REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-PUKELSHEIM-2006].
