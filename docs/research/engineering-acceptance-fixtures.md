# Acceptance fixtures AF-01 to AF-15: independent harness

This page records how the acceptance fixtures `AF-01` to `AF-15` are checked
against the capabilities that already exist in the library (ADR-0342).

The harness has two separate parts.

- The producer, `tests/engineering_oracles.py`, computes every target from the
  definitions: exact `fractions.Fraction` arithmetic, closed forms,
  enumeration, and 60-digit `decimal` evaluation for irrational numbers. It
  imports nothing from `uncertis`, NumPy or SciPy; a meta-test checks this by
  syntax tree and in a clean interpreter. Each fixture function carries its
  derivation in its docstring and verifies its own algebra.
- The consumer, `tests/test_engineering_acceptance_fixtures.py`, calls the
  public APIs and compares them with the producer data. It also runs negative
  controls (a wrong model that must not reproduce the target) and refusal
  checks. SciPy and NumPy appear only as optional comparators, guarded by
  `importlib.util.find_spec`.

Tolerances: relative `1e-12` of the target where the arithmetic is a finite
sequence of floating-point operations, exact equality where the inputs and
results are exact binary numbers, fixed seeds and four Monte Carlo standard
errors for simulated checks. The large-offset moments of `AF-06` use one unit
in the last place of the mean for the mean and `1e-12` relative for the
variances, because a relative `1e-12` of `1e12` would be as large as the
variance itself.

## Status of each fixture

Status values: `reproduced` (the existing API reproduces the target),
`gap: no API` (the capability does not exist), `gap: behaviour` (the API exists
and differs from the fixture requirement). A fixture can carry both
`reproduced` and a stated partial gap.

| ID | Definition | Producer | Consumer tests | Existing API used | Status |
|---|---|---|---|---|---|
| AF-01 | SPD matrix `[[4,1],[1,3]]`: factor, solve, log-determinant, inverse; refusals for asymmetric, indefinite and singular input | `af_01` | `test_af_01_python_backend_factorization`, `test_af_01_numpy_backend_factorization`, `test_af_01_indefinite_and_singular_matrices_are_refused`, `test_af_01_cholesky_reads_only_the_lower_triangle` | `numerics.linalg.cholesky`, `solve_spd`, `log_det_spd`, backend `factorize` (Python and NumPy), `DenseCovariance`, `symmetrize` | reproduced; partial gap: behaviour (`numerics.linalg.cholesky`, `log_det_spd` and the backends read only the lower triangle and do not refuse an asymmetric matrix; `DenseCovariance`, `MultivariateNormal` and `symmetrize` do) |
| AF-02 | Four readings sharing one campaign offset: determinant 17, solve of ones, variance of the mean 17/4 against the wrong 5/4, subset order, two sessions block diagonal | `af_02` | `test_af_02_structured_woodbury_solve_and_logdet`, `test_af_02_variance_of_the_mean`, `test_af_02_subset_keeps_the_requested_order`, `test_af_02_two_sessions_are_block_diagonal`, `test_af_02_structured_route_never_forms_the_dense_matrix` | `uq.SourceGraph`, `source_graph_covariance`, `SourceGraphCovariance`, `LowRankPlusDiagonalCovariance` | reproduced; the no-dense-path check guards the named dense entry points and bounds every matrix given to a dense solver by the rank (1), it is not a proof for other routes |
| AF-03 | Information floor of repeated readings with a shared offset, with and without one calibration reading; calibration alone gives zero gain | `af_03` | `test_af_03_four_readings_without_calibration`, `test_af_03_one_calibration_reading`, `test_af_03_calibration_alone_has_zero_information`, `test_af_03_calibration_is_not_submodular` | `measurement.design.design_information`, `SharedNuisanceModel`, `shared_offset_information_gain`, `calibration_information_gain`, `uq.SourceGraph` | reproduced |
| AF-04 | Jacobian-vector, vector-Jacobian and Hessian-vector products | in the consumer test | `tests/test_derivative_products.py` | `numerics.jacobian_vector_product`, `value_and_vjp`, `value_and_hvp`, `strict_kinks` | reproduced (ADR-0343) |
| AF-05 | Linear Gaussian posterior with a shared source: mean, covariance, evidence, goal variances, score; the unidentifiable direction is not shrunk | `af_05` | `test_af_05_posterior_mean_and_covariance`, `test_af_05_goal_variances_and_information_gain`, `test_af_05_source_likelihood_matches_value_score_and_information`, `test_af_05_dense_multivariate_normal_log_likelihood` | `inverse.linear_gaussian_posterior`, `stats.multivariate.MultivariateNormal`, `uq.SourceLikelihood`, `numerics.linalg.DenseCovariance` | reproduced for the dense route; matrix-free, automatic-differentiation and structured-covariance routes are not covered here |
| AF-06 | Streaming moments of data near 10^12: all partitions, merge orders, empty blocks, frequency weights; naive formula wrong | `af_06` | `test_af_06_every_contiguous_partition_and_merge_order`, `test_af_06_running_covariance_all_partitions_and_orders`, `test_af_06_integer_weights_equal_replication`, `test_af_06_naive_sum_of_squares_is_wrong` | `stats.descriptive.RunningMoments`, `RunningCovariance`, `WeightedRunningMoments` | reproduced |
| AF-07 | Implicit solve: tangent, adjoint, certification | in the consumer test | `tests/test_implicit_derivatives.py` | `numerics.linear_implicit_tangent`, `linear_implicit_adjoint`, `residual_implicit_tangent`, `residual_implicit_adjoint` | reproduced (ADR-0344) |
| AF-08 | ODE state and event-time sensitivity | in the consumer test | `tests/test_ode_event_sensitivity.py` | `numerics.rk4_state_sensitivity`, `rk4_event_sensitivity` | reproduced for fixed-step RK4, one event, no reset (ADR-0345) |
| AF-09 | Gaussian quadratic quantity of interest: exact moments, first-order bias | `af_09` | `test_af_09_exact_gaussian_quadratic_moments`, `test_af_09_first_order_propagation_at_the_stationary_point`, `test_af_09_second_order_behaviour_is_exact_for_these_polynomials`, `test_af_09_vector_quadratic_by_wick_pairings` | `uq.gaussian_quadratic_moments`, `uq.propagate_gum` | reproduced; partial: the goal-oriented approximation is not covered, and the Monte Carlo checks are producer self-checks that call no library API |
| AF-10 | Exhaustive allocation of a budget of 4 between readings and calibration; exact tie at different cost | `af_10` | `test_af_10_full_enumeration_table`, `test_af_10_best_allocation_and_counts`, `test_af_10_exact_utility_tie_at_different_cost`, `test_af_10_infeasible_budgets_are_refused` | `measurement.design.search_calibration_allocation`, `design_effective_variance` | reproduced |
| AF-11 | Probability that a centred isotropic Gaussian lies in a disc: `-expm1(-0.005)`; rotation and joint scaling invariance | `af_11` | `test_af_11_series_and_collision_probability_equal_expm1`, `test_af_11_rotation_leaves_the_probability_unchanged`, `test_af_11_scaling_sigma_and_radius_together_changes_nothing`, `test_af_11_invalid_inputs_are_refused` | `engineering.aerospace.chan_series_probability`, `collision_probability`, `plane_encounter` | reproduced |
| AF-12 | One-sided exact bound after zero observed events | in the consumer test | `tests/test_rare_event_bounds_two_phase.py` | `stats.inference.clopper_pearson_bound` | reproduced (ADR-0346) |
| AF-13 | Two-phase importance sampling correction | in the consumer test | `tests/test_rare_event_bounds_two_phase.py` | `uq.monte_carlo.estimate_two_phase_importance`, `two_phase_contribution`, `defensive_mixture` | reproduced (ADR-0346) |
| AF-14 | Gaussian with parameter-dependent variance: information 3, score 5 | `af_14` | `test_af_14_mean_variance_information_and_score`, `test_af_14_negative_control_without_the_covariance_derivative`, `test_af_14_score_is_the_derivative_of_an_independent_log_density` | `measurement.design.gaussian_fisher_information`, `ParameterGaussianModel` | reproduced |
| AF-15 | Covariance of the valid outputs of a two-tap FIR map, with and without a shared input offset | `af_15` | `test_af_15_sandwich_independent_and_shared_offset`, `test_af_15_fir_filter_covariance_on_the_reversed_causal_setup` | `numerics.linalg.sandwich`, `measurement.fir_filter_covariance` | reproduced (sandwich and FIR); PyDynamic parity not run |

## Notes on the mapping and on observed behaviour

- `AF-15` and the library filter. The library filter is causal; the fixture
  outputs `x0 + x1/2` and `x1 + x2/2` are the valid outputs of taps `(1, 1/2)`
  applied to the time-reversed input `(x2, x1, x0)`, in the opposite order.
  The covariance of that route is the fixture covariance with rows and columns
  swapped. For unit variances the two coincide; the check with input variances
  `(1, 2, 4)` separates them.
- `AF-10` has an exact utility tie between the designs (3 readings, 0
  calibrations) and (2, 2), both with effective variance 7/12 at costs 3 and 4.
  With a tie tolerance of 0.1 four designs are tied and the search returns the
  cheapest of them, a design that is not the maximum of the utility.
- `AF-09`: `propagate_gum` with `order=2` reproduces the exact mean and
  variance for these two polynomial models. That is recorded as observed
  behaviour for quadratics and is not a statement about other models.
- `AF-11`: the small-object method is about 0.25% above the exact value in
  this case and its reported error estimate equals that excess; it is not used
  to certify the fixture.
- `AF-01`: see the status cell for the asymmetric-input behaviour.
