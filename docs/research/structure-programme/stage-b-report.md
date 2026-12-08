# Stage B report: flow maps, state-space processes and sparse derivatives in solvers

Stage B of the programme delivers three pieces on the carriers of stage A:
polynomial flow maps with the moments of polynomial maps (ADR-0561),
semiseparable operators with state-space Gaussian processes (ADR-0562), and
sparse derivatives as providers of the existing solvers (ADR-0563). Every
statement below names the file or the command it comes from. "Run" means run
for this report on the stated interpreter; a value not produced by a run is
not given.

## 1. What was implemented

| Item | Where | Ledger rows |
|---|---|---|
| Taylor map of the discrete flow of explicit Euler, Heun and the classical Runge-Kutta method in the initial state and in parameters, on uniform, supplied and backward meshes; state transition matrix, parameter sensitivity, state transition tensors up to the truncation order; evaluation at a displacement; comparison with the halved mesh and a Richardson estimate | `src/uncertis/numerics/differential_algebra/flow.py` | SP-01-07, SP-01-08, SP-01-09 |
| Moments of a centred Gaussian on monomials by the recursion of Stein's identity; mean and covariance of the image of a Gaussian under a `TaylorMap`, for every truncation order up to the order of the map | `src/uncertis/numerics/differential_algebra/moments.py` | SP-01-10 |
| Symmetric semiseparable-plus-diagonal matrix in generator form with transitions: product, entry, dense form, `LDL'` factorization, solve, determinant, inertia, lower bound of the condition number; floating point or rational arithmetic | `src/uncertis/numerics/linalg/semiseparable.py` | SP-03-04 |
| Matrix exponential (scaling, Taylor polynomial, squaring), discretization of a linear stochastic differential equation by one block exponential, continuous Lyapunov equation, stationary covariance with a refusal of an indefinite solution | `src/uncertis/numerics/linalg/lyapunov.py` | SP-03-02 |
| Matern kernels of smoothness 1/2 to 13/2 in state-space form, sums and products; log-likelihood by a Kalman filter, its gradient by forward-mode differentiation, posterior by a Rauch-Tung-Striebel smoother, and the likelihood by the semiseparable factorization | `src/uncertis/uq/surrogates/state_space_gp.py` | SP-03-01, SP-03-03, SP-03-05 |
| Providers of sparse Jacobians, Hessians and weighted constraint Hessians with a pattern detected once (again at every point for data-dependent branches), cached by point; least squares on the matrix-free Levenberg-Marquardt solver; a problem of the sparse interior-point method declared from functions | `src/uncertis/numerics/optimize/sparse_derivatives.py` | SP-02-09 |

The signature snapshot gains 37 entries against the base commit `7d0dbd53`,
with none removed and none changed (comparison of `docs/api-signatures.json`
with the version at the base commit): 9 in
`uncertis.numerics.differential_algebra`, 3 of them also exported from
`uncertis.numerics`, 7 in `uncertis.numerics.linalg`, 7 in
`uncertis.numerics.optimize` and 11 in `uncertis.uq.surrogates`. All 37 carry
the experimental label. At the commit of this stage the generated API
reference counts 7096 public names against 7059 (`docs/api-reference.md`,
`README.md` at the base commit), and the equation registry 3459 entries
against 3436. No existing solver, filter
or Gaussian process was changed.

Three deviations from the ledger as it stood before the stage:

- The filter and the smoother of the state-space process are written in the
  surrogate module. The ledger asked for "the existing filter"; the layer
  rule of `tests/test_architecture.py` places `uq.surrogates` below
  `inverse.filtering`, so the import is not allowed.
- No step-size control was built for the flow expansion (SP-01-08). A mesh
  chosen beforehand can be supplied.
- The dense Gauss-Newton and Levenberg-Marquardt solvers, Fisher information
  and design do not use the providers (SP-02-09 is partial).

## 2. What was verified independently

The four new test files hold 277 tests. Their references do not import the
code they check:

- `tests/test_differential_algebra_flow.py` (77 tests): a stepper on exact
  rational polynomials written in the test file, for the three methods on
  uniform, nonuniform and backward meshes, with and without parameters;
  closed forms for linear systems and for `y' = y^2`; the dense forward-mode
  Jacobian and Hessian of the existing fixed-step integrator; differences at
  50 digits for third-order entries; an independent sum over pairings for
  the moments up to degree six, closed forms, and a seeded sample.
- `tests/test_semiseparable.py` (78 tests): dense rational arithmetic for
  every operation of the matrix class, `mpmath` for the exponential and the
  discretization, the residual in rational arithmetic for the Lyapunov
  solution.
- `tests/test_state_space_gp.py` (66 tests): the Bessel form of the Matern
  covariance at 40 digits; a dense multiprecision computation of the
  likelihood, the gradient (central differences) and the posterior; the
  dense Gaussian process of the library.
- `tests/test_sparse_derivative_solvers.py` (56 tests): Jacobians and
  Hessians derived by hand, dense reverse-mode differentiation, the
  matrix-free and the dense least-squares solvers, and interior-point
  problems with hand-written derivatives.

| Environment | Result of the four files |
|---|---|
| Python 3.11.15, Windows | 277 passed, 3941 subtests |
| Python 3.13.14, Windows | 277 passed, 3941 subtests |
| Python 3.11.18, Linux (`python:3.11-slim`, tree of commit `bca9e3c2` piped in by `git archive`) | 277 passed, 3941 subtests |

On Python 3.12.1 on Windows the four files give 277 passed, 3941 subtests
at the tip of the branch (commit `1adc7e3f`).

Agreement with the dense routes on the shared cases, which the gate of this
stage asks for:

| Shared case | Test | What is asserted |
|---|---|---|
| Jacobian and Hessian of the final state of the fixed-step integrator | `FlowFloatReferenceTests` | the state transition matrix, the parameter sensitivity and the second-order tensor agree with the dense forward-mode derivatives of `integrate_fixed_step` (relative `1e-13` for the matrix, `1e-11` for the sensitivity) |
| Gaussian log-likelihood | `TestLogLikelihood.test_both_routes_match_the_dense_reference` | filter and semiseparable route within a relative `1e-10` of the dense multiprecision value |
| Posterior mean and variance | `TestPosterior.test_posterior_at_data_and_query_points_matches_dense` | within a relative `1e-10` of the dense posterior |
| Gradient of the likelihood | `TestGradient.test_gradient_matches_dense_central_differences` | within a relative `1e-9` |
| The dense Gaussian process of the library | `TestLogLikelihood.test_agreement_with_the_dense_gaussian_process_of_the_library` | value and gradient for Matern 3/2 and 5/2 within a relative `1e-8`, with the nugget `1e-10` of the dense route added to the noise |
| Least squares | `LeastSquaresTests.test_solution_agrees_with_dense_least_squares` | the solutions differ by less than `1e-6`; both solvers stop on a gradient tolerance |
| Interior-point problems | `InteriorPointProblemTests` | on five problems the run from declared functions has the status and the iteration count of the run from hand-written derivatives, and the point, the value and the multipliers within `1e-10` |
| No dense matrix behind a structured interface | `LeastSquaresTests.test_no_dense_matrix_is_formed`, `InteriorPointProblemTests.test_no_dense_matrix_is_formed_by_the_interior_point_run` | the dense route is patched and must not be called. For the semiseparable class nothing of the kind is asserted: `TestSemiseparableAtScale` factors a matrix of 2000 points and never asks for its dense form |

Guards and static checks, run on Python 3.12.1 on Windows:

- The thirteen guard files (`test_documentation_contract`, `test_stability`,
  `test_architecture`, `test_api_reference`, `test_math_reference`,
  `test_presentation`, `test_measurement_protocols`, `test_sbom`,
  `test_verification_helpers`, `test_guide_figures`,
  `test_documentation_examples`, `test_release_evidence`,
  `test_oracle_registry`): the first run gave 376 passed and 4 failed. Two
  failures were the deck data, which holds counts of the tree and was
  rebuilt. Two were `test_release_evidence`, which requires every labelled
  module to export a name through its area package: `flow_expansion`,
  `FlowExpansion` and `gaussian_moments_of_map` were then exported from
  `uncertis.numerics`. The seven files touched by these repairs were run
  again: 179 passed.
- `ruff check .`: clean. `ruff format --check` on the ten new source and
  test files and on the benchmark script: clean.
- `mypy src/uncertis`: no issues in 1079 source files.

## 3. Mutation results

`python tools/mutation_check.py --only structure_` on Python 3.12.1 runs the
32 mutants of stage A and the 38 of stage B: 70 killed, 0 survived, 0
invalid or in error; score killed / (killed + survived) = 1.00. The run
reports the source and tests tree unchanged and exits with 0. Every mutant is
a textual change of the source, run on a temporary copy against the unittest
ids registered with it (origins `ADR-0561`, `ADR-0562`, `ADR-0563`).

| Defect class | Mutants | Killed | Names (prefix `structure_`) |
|---|---|---|---|
| Incorrect integrator stage (weights, stage time) | 3 | 3 | `flow_heun_weight`, `flow_rk4_weights`, `flow_rk4_midpoint_time` |
| Wrong error estimate | 1 | 1 | `flow_richardson_divisor` |
| Missing or wrong mixed derivatives | 1 | 1 | `flow_tensor_keeps_parameter_indices` |
| Failure not attributed to its step | 1 | 1 | `flow_step_error_is_not_named` |
| Incorrect moment recursion or covariance | 3 | 3 | `moments_stein_factor`, `moments_covariance_keeps_the_mean`, `moments_asymmetric_covariance_accepted` |
| Incorrect semiseparable recursion | 5 | 5 | `semisep_matvec_skips_the_transition`, `semisep_weight_forgets_the_schur_term`, `semisep_update_drops_the_pivot`, `semisep_forward_solve_skips_the_transition`, `semisep_condition_bound_inverted` |
| Singular or indefinite matrix accepted | 2 | 2 | `semisep_rounding_residue_is_a_pivot`, `semisep_nonpositive_pivot_accepted` |
| Incorrect transition matrix | 2 | 2 | `ssgp_transition_without_decay`, `lti_one_squaring_short` |
| Incorrect process covariance | 3 | 3 | `ssgp_prediction_forgets_the_prior`, `lti_noise_without_the_transpose`, `lti_block_sign` |
| Wrong innovation covariance | 2 | 2 | `ssgp_noiseless_repetition_reaches_the_filter`, `ssgp_innovation_residue_accepted` |
| Incorrect likelihood normalization | 1 | 1 | `ssgp_likelihood_constant` |
| Invalid stationary covariance | 3 | 3 | `ssgp_derivative_covariance_sign`, `ssgp_product_covariance_order`, `lti_indefinite_stationary_covariance_returned` |
| Other defects of the process (smoother gain, generator of the matrix route, argument check) | 3 | 3 | `ssgp_gain_transposed`, `ssgp_semiseparable_generator`, `ssgp_infinite_smoothness` |
| Stale pattern or stale matrix | 2 | 2 | `spd_pattern_never_detected_again`, `spd_cache_ignores_the_point` |
| Missing structural nonzero | 1 | 1 | `spd_supplied_pattern_unchecked` |
| Wrong product or wrong block | 3 | 3 | `spd_vjp_is_the_forward_product`, `spd_equality_block_takes_the_inequality`, `spd_affine_rows_get_a_hessian` |
| Misleading count or message | 2 | 2 | `spd_sweeps_of_the_last_jacobian`, `spd_residual_is_called_function` |

The class "missing dependence on observation intervals" of the programme's
list is covered by `ssgp_transition_without_decay` and by the two mutants
that skip a transition of the semiseparable recursion.

One mutant survived its first run. `semisep_condition_bound_inverted`
returns the reciprocal of the condition bound; it was registered with the
class `TestSemiseparableConditioning`, which asserted that the bound does
not exceed the true condition number and nothing about its lower side. The
tests that pin the value are in `TestSemiseparableFactorization`. The class
now also asserts that the bound exceeds one, the mutant is registered with
both classes, and it is killed.

One candidate was not registered because it is equivalent: a weighted
Hessian provider that detects its pattern with the weights of the first call
instead of unit weights. The detection propagates dependencies and never
reads the numeric weights, so the two programs return the same pattern.

## 4. What was proved

Nothing was proved formally. No Lean file was added; ledger row SP-10-01
stays as it was. The equation registry carries written derivations for the
moment recursion ([EQ-DA-MOMENT-001]), the factorization on the generators
([EQ-LINALG-SEMISEP-003]), the bound of the condition number by the pivots
([EQ-LINALG-SEMISEP-005]) and the closed form of the Matern transition
([EQ-SUR-SSGP-002]). They are arguments on paper, checked by tests on
instances, not machine-checked proofs.

## 5. Benchmarks A to C

`docs/research/structure-programme/tools/benchmark_stage_b.py` wrote
`benchmark-stage-b.json`, which is next to this report. The run:

- Intel Core i7-9750H (6 cores, 12 logical processors, 2.6 GHz nominal),
  15.9 GB memory, Windows 11, CPython 3.12.1, one thread, pure Python.
- **The machine was not idle.** Five samples of the processor load just
  before the run were 52, 49, 6, 100 and 90 percent, 0.6 GB of memory was
  free, and eight other Python processes were running.
- Each time is the smallest of five repetitions with `time.perf_counter`
  (one repetition for the dense Gaussian process). Peak memory is the peak
  of Python allocations traced by `tracemalloc` in a separate run.

The counts and the differences are properties of the algorithms and are
reproducible. The times are one measurement on a loaded machine: they are
good for orders of magnitude and for the direction of a trend, and no
conclusion should rest on a ratio below two.

A first version of the script had two errors, both found when the numbers
were read and before any was reported: it added the reference state to the
value of the map a second time, which gave a constant difference of 0.67,
and it called the dense Jacobian "one sweep per unknown" where the dense
forward mode makes one evaluation with as many tangents as unknowns. Both
were corrected and the run repeated.

### A. Nonlinear propagation: one flow map against direct integration

Duffing oscillator with damping and forcing, two states, the classical
Runge-Kutta method, 80 steps of 0.05; 200 displaced initial states on
circles of radius `r` around the reference state. Direct integration costs
320 right-hand side evaluations and 0.73 ms per sample. The map is built by
one expansion with the same 320 evaluations on series, then evaluated per
sample. The difference is between the map and the same integrator: it is
the truncation of the polynomial and says nothing about the integrator's
own error.

| Order | Coefficients per component | Construction (ms) | Per sample, map (us) | Samples to amortize | Difference, r = 0.01 | r = 0.05 | r = 0.2 | r = 0.5 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 33 | 26 | 47 | 8.1e-05 | 0.002 | 0.034 | 0.23 |
| 2 | 6 | 36 | 21 | 51 | 5.2e-07 | 6.6e-05 | 0.0045 | 0.073 |
| 3 | 10 | 51 | 25 | 72 | 3.2e-09 | 2.1e-06 | 5.7e-04 | 0.024 |
| 4 | 15 | 100 | 79 | 161 | 2.4e-11 | 7.6e-08 | 8.6e-05 | 0.0094 |
| 6 | 28 | 130 | 96 | 197 | 1.0e-15 | 4.6e-11 | 9.5e-07 | 8.7e-04 |

Reading: the map is 8 to 35 times cheaper per sample than direct
integration here and pays for its construction after 47 to 197 samples.
Its accuracy is local. At `r = 0.5` the map of order six is still off by
`9e-4` and the map of order one by `0.23`; nothing in the map says so. The
difference falls by a roughly constant factor per order at a fixed radius,
which is the behaviour of a convergent expansion inside its radius; the
radius itself was not estimated. The two-state problem flatters the map:
the number of coefficients is `C(d + p, p)` and grows fast with the
dimension `d`.

### B. Sparse derivatives

A tridiagonal nonlinear residual with as many equations as unknowns. Both
Jacobian routes evaluate the residual once: the dense forward mode with one
tangent per unknown, the compressed route with one tangent per color.

| Unknowns | Stored entries | Tangents, dense | Tangents, compressed | Dense (ms) | Compressed (ms) | Compressed, first point (ms) | Largest entry difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 88 | 30 | 3 | 2.1 | 7.6 | 16 | 0 |
| 60 | 178 | 60 | 3 | 2.9 | 11 | 25 | 0 |
| 120 | 358 | 120 | 3 | 20 | 28 | 45 | 0 |
| 240 | 718 | 240 | 3 | 29 | 46 | 54 | 0 |
| 480 | 1438 | 480 | 3 | 95 | 160 | 160 | 0 |
| 960 | 2878 | 960 | 3 | 710 | 180 | 490 | 0 |

Reading: three tangents suffice at every size, and the entries are
identical to those of the dense route. In wall time the compressed route is
**slower** than the dense forward mode up to 480 unknowns and faster only
at 960. The cause was not profiled: the dense forward mode carries its
tangents in tuples inside one evaluation, and where the compressed route
spends its time is not known from this run. The first point,
which includes the detection of the pattern, costs up to three times a
later one.

| Unknowns | Route | Iterations | Jacobians | Tangents and adjoint sweeps | Stored-matrix products | Time (ms) |
|---:|:---|---:|---:|---:|---:|---:|
| 30 | sparse provider | 3 | 4 | 12 | 197 | 47 |
| 30 | matrix-free | 3 | 0 | 197 | 0 | 130 |
| 30 | dense | 4 | 5 | 150 | 0 | 10 |
| 60 | sparse provider | 3 | 4 | 12 | 325 | 110 |
| 60 | matrix-free | 3 | 0 | 325 | 0 | 440 |
| 60 | dense | 4 | 5 | 300 | 0 | 60 |
| 120 | sparse provider | 3 | 4 | 12 | 341 | 210 |
| 120 | matrix-free | 3 | 0 | 341 | 0 | 1000 |
| 120 | dense | 4 | 5 | 600 | 0 | 360 |

Reading: the three solvers reach the same solution (largest difference
between the sparse and the matrix-free route `2.2e-16`, between the sparse
and the dense route `2.7e-11`). The sparse route differentiates 12 tangents
in a whole solve where the matrix-free route needs 197 to 341 derivative
products (tangents and adjoint sweeps together), and it is 3 to 5 times faster than the matrix-free route at every
size. Against the dense solver it loses at 30 and 60 unknowns and wins at
120. The dense solver was not timed beyond 120 unknowns.

### C. Gaussian process on a line

Matern 3/2 kernel, irregular times, noise variance 0.05. The dense route
builds the covariance matrix and factorizes it by Cholesky. The last two
columns are absolute differences of the log-likelihood values.

| Observations | Filter (ms) | Semiseparable (ms) | Dense (ms) | Filter (kB) | Semiseparable (kB) | Dense (kB) | Filter - semiseparable | Filter - dense |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 3.9 | 6.3 | 370 | 7.4 | 70 | 630 | 3.6e-14 | 2.1e-14 |
| 200 | 7.5 | 26 | 1600 | 9.6 | 140 | 2500 | 4.3e-14 | 1.3e-13 |
| 400 | 19 | 20 | 8300 | 21 | 290 | 9700 | 1.1e-13 | 6.8e-13 |
| 1000 | 26 | 43 | NOT_RUN | 67 | 740 | NOT_RUN | 1.5e-12 | NOT_RUN |
| 4000 | 110 | 180 | NOT_RUN | 280 | 2900 | NOT_RUN | 0 | NOT_RUN |

Reading: the three routes agree to `7e-13` in absolute terms on values of
order `-46` to `-223`, and the two linear routes to `1.5e-12` at 1000
observations. The difference of exactly zero at 4000 observations is a
coincidence of this data set: on five other seeds of the same size the two
routes differ by `2e-13` to `3e-12` (one to thirteen units in the last
place). The time of the filter and of the semiseparable route grows roughly in
proportion to the number of observations, and the time of the dense
route by a factor of 4 to 5 when the number doubles; at 400 observations
the filter is about 400 times faster and uses about 470 times less
traced memory. The dense route was not run above
400 observations.

## 6. Defects and negative findings

Every defect below except SB-12 was found by a test or a probe of this
stage before the code was committed. Severities follow ADR-0481.

| ID | Severity | Finding | State |
|---|---|---|---|
| SB-01 | P0 by definition (a number returned as a result where none exists), on an input outside ordinary use | With a zero noise variance and two observations at one time the covariance matrix is singular. The exact innovation variance and pivot are zero; in floating point they came out as positive residues of a few units in the last place and were divided by. Reproduced on a copy of the final source without the three refusals, 200 seeded cases per kernel: the filter returned a number in 27 cases for a sum of two kernels and in 90 for a sum of three; the semiseparable route in 1 case for each single Matern and product kernel, in 40 and in 48 for the sums. The first values returned ranged from `-7e12` to `-8e16` | fixed: a noiseless repetition is refused before any recursion, and a pivot or an innovation variance not above the rounding error of its own evaluation is refused. Failing tests were written first (`TestRefusals`, `TestSemiseparableNumericalSingularity`); three mutants guard the refusals |
| SB-02 | P3 | An overflow inside a step of the flow expansion was raised by the series layer without the step; the check that should have named it was unreachable | fixed; `FlowValidationTests.test_overflow_error_names_the_step` failed first |
| SB-03 | P3 | `matern_kernel` raised `OverflowError` for an infinite smoothness where its documentation promises `ValueError` | fixed; `TestMaternKernel.test_infinite_nu_is_a_value_error` |
| SB-04 | P2 | With a supplied pattern the Jacobian provider counted the detection twice | fixed; the counters are asserted in `JacobianProviderTests` |
| SB-05 | P3 | `sparse_least_squares` named the argument "function" when the residual was not callable | fixed; `ValidationTests.test_non_callable_residual_names_the_residual` |
| SB-06 | limitation | The closed-form Matern transition loses accuracy with the smoothness and the length of the step, because the powers of the nilpotent part cancel: the tests hold it to `1e-13` of the largest entry up to `nu = 9/2` and to `2e-11` for `11/2` and `13/2` | stated in ADR-0562 |
| SB-07 | limitation | The matrix exponential returns no error bound, and the squaring can amplify rounding for a strongly nonnormal matrix | stated in ADR-0562 and in the docstring |
| SB-08 | limitation | The refusal level of a pivot is a necessary condition, not a sufficient one: a pivot above it can still be dominated by rounding of earlier steps. `condition_lower_bound` is the diagnostic there | stated in ADR-0562 |
| SB-09 | negative result | The compressed Jacobian is slower in wall time than the dense forward mode below several hundred unknowns on a tridiagonal residual (section 5, B) | measured; the cost of one provider call was not profiled |
| SB-10 | limitation | The step-halving estimate of the flow coefficients is an estimate. A mesh that resolves the reference trajectory can be outside the asymptotic range for coefficients of high degree | stated in ADR-0561; `FlowStepHalvingTests.test_estimate_is_within_a_factor_two_of_the_true_error` holds on its case only |
| SB-11 | limitation | In rational arithmetic the size of the coefficients of a flow expansion grows fast with the number of steps on a nonlinear right-hand side; exact runs are for short meshes | stated in ADR-0561; the growth was not measured |
| SB-12 | P3 | `tests/test_semiseparable.py` and `tests/test_state_space_gp.py` set the precision of `mpmath` at import only, so their references depended on the test modules that ran before them. The guard `test_assurance_reference_precision` was not among the guard files run for this stage and failed in the run of the whole suite | fixed in commit `1adc7e3f`: both modules repeat the assignment in `setUpModule` |

SB-12 was found after the first six commits of the stage, by the run of
the whole suite; every other defect was found before its code was
committed. No defect of severity P0 or P1 is open in the stage B code.

## 7. Literature: read and not read

No source was opened for this stage. The six references added to
`docs/references.md` (Park and Scheeres 2006, Isserlis 1918, Eidelman and
Gohberg 1999, Foreman-Mackey and others 2017, Van Loan 1978, Hartikainen and
Sarkka 2010) had their bibliographic records checked against Crossref, and
each entry says that the source was not consulted. The formulas of the
stage are derived in the equation registry and checked against exact
arithmetic, multiprecision values and dense computations instead of being
taken from a text.

Nothing in this stage is claimed to be new. Jet transport through a
Runge-Kutta method, state transition tensors, moments of Gaussian
polynomials, generator representations of semiseparable matrices,
state-space forms of Matern kernels with Kalman filtering and smoothing, and
compressed derivatives inside optimizers are established methods; the work
here is an implementation with independent verification inside this
library.

## 8. Not run, not done

- Comparison with an established differential-algebra, sparse
  differentiation or state-space Gaussian process library: `NOT_RUN`, none
  is installed.
- Benchmarks D to G: `NOT_RUN`; their objects belong to later stages.
- The dense Gaussian process above 400 observations and the dense
  least-squares solver above 120 unknowns: `NOT_RUN` (cost in pure Python).
- Times on an idle machine: `NOT_RUN`.
- The whole test suite on this branch: stopped after 10690 of 20684 tests
  (section 9).
- The mutants and the guard files on Linux and on Python 3.11 and 3.13:
  `NOT_RUN` (the four new test files were run there).
- Lean proofs (SP-10-01) and `NumericalEvidence` records on the new results
  (SP-09-01): not done.
- Step-size control, a domain of validity of a flow map, remainder bounds,
  implicit and symplectic integrators: not done.
- Periodic, quasi-periodic and squared-exponential kernels, inputs of
  dimension above one, a square-root filter, banded and hierarchical
  operators, a Toeplitz solve through a structured representation: not
  done.
- Sparse providers in the dense least-squares solvers, in Fisher
  information and in design: not done.
- Orbital and entry applications (SP-01-13): not started.

## 9. Whole test suite and gate to stage C

**The whole test suite did not finish on this branch.** It was started
on commit `05095e03` (`python tools/ci_test_report.py`, the command of
the continuous integration, which is unittest discovery over `tests`;
Python 3.12.1 on Windows) and stopped after 80 minutes, because the
integration of the branch runs both whole suites on the merged tree and
two such runs on one machine slow each other down. At that point 10690
of the 20684 discovered tests had run: 10587 passed, 87 were skipped, 13
were marked as unexpected successes and 1 as an expected failure (none
of the four new test files carries such a mark), and 2 failed. The 9994
tests of the 410 modules after `test_mcmc_diagnostics_autodiff` in
discovery order were not run. A partial run is not a pass, and none is
claimed.

The two failures were one defect of this stage (SB-12 in section 6):
`test_assurance_reference_precision` found that
`tests/test_semiseparable.py` and `tests/test_state_space_gp.py` assigned
the precision of `mpmath` at import only. Both now repeat the assignment
in `setUpModule` (commit `1adc7e3f`, which changes these two test files
and nothing else). Run after the repair: the guard and the two files,
148 passed; and the five test files of the part that was not run which
scan the tree and were not among the thirteen guard files
(`test_measurement_fixture_coverage`, `test_packaging_metadata`,
`test_prerequisite_guides`, `test_proof_matrix`,
`test_release_evidence_m5`), 53 passed and 11 skipped. The statement that
the whole suite passes with stage B has to come from the runs on the
merged tree.

The gate of `README.md` asks for independent references that pass, the
listed mutants killed, lint and types clean, and agreement with the dense
routes on the shared cases. Sections 2, 3 and 5 give each of them. No
defect of severity P0 or P1 is open in the stage B code (section 6). The
run of the whole suite, which the stage was also asked for, is open as
stated above.

Follow-ups that do not block the gate:

- Profile one call of the sparse Jacobian provider; the measured overhead
  (SB-09) suggests that the plan or the assembly can be made cheaper.
- A transition of the Matern kernels of high smoothness that does not lose
  digits at long steps (SB-06).
- The matrix-free Levenberg-Marquardt solver stopped on its iteration limit
  on a nonconvex probe problem where the dense solver converged to a lower
  cost. This is the behaviour of an existing solver, observed in a probe
  and not investigated.

Stage C (tensor trains, cluster trees, low-rank blocks) needs a decision of
its own.
