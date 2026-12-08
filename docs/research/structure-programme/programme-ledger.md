# Programme ledger: structure-exploiting computation

One row per item. The identifier is `SP-<phase>-<number>`; the phase numbers
are those of the programme. Sources are named in
[literature-review.md](literature-review.md); the state of the checkout
before the programme is in [repository-audit.md](repository-audit.md).

Status values:

- `verified`: implemented, tested against a reference that does not use the
  code under test, tests run and passing, the listed mutants killed.
- `partial`: part verified; the rest is stated in the row.
- `proposed`: not started.
- `deferred`: moved to a later stage, with the reason.
- `not applicable`: the item does not exist until a later stage creates its
  object.

Requirements that hold for every row and are not repeated in it:

- The reference of a test does not import the code it checks.
- A truncation, a compression or an approximation states its error, and says
  whether the statement is a proved bound, an estimate or an observed value.
- A structural zero is a statement about the program, never about one
  evaluation point.
- No dense matrix is formed behind an interface that promises a structured
  one.
- A method is labelled experimental in `core.stability` until its evidence
  supports more.

## Phase 0. Audit and literature

| ID | Objective and task | Verification requirement | Acceptance criterion | Depends on | Status |
|---|---|---|---|---|---|
| SP-00-01 | Inventory of every capability the programme names, with one of seven status classes | Each row names the file read; absence claims are separated from capability claims | [repository-audit.md](repository-audit.md) covers the 33 named capabilities and the proposed ones | none | verified |
| SP-00-02 | Dependency graph from infrastructure to existing consumers | Each consumer row was checked in the source | [dependency-graph.md](dependency-graph.md) | SP-00-01 | verified |
| SP-00-03 | Literature review from primary sources | Each source has an identifier checked against a bibliographic database and a read or not-read mark | [literature-review.md](literature-review.md) | none | partial: most sources were verified bibliographically and not opened |
| SP-00-04 | This ledger | n/a | Objectives, tasks, verification, benchmarks, dependencies, acceptance criteria and open questions are present | SP-00-01 to SP-00-03 | verified |

## Phase 1. Differential algebra and high-order maps

| ID | Objective and task | Verification requirement | Acceptance criterion | Depends on | Status |
|---|---|---|---|---|---|
| SP-01-01 | Truncated multivariate power series: index sets by total degree and by per-variable degree, sparse storage, sum, product, quotient, integer and real powers | Exact rational reference arithmetic keyed by exponent tuples; closed-form families | Coefficients equal the exact reference in rational arithmetic and agree to rounding in floating point | none | verified (stage A): `tests/test_differential_algebra.py`, classes `TestMonomialBasis`, `TestNormalisation`, `TestExactRing`. Storage skips zero coefficients; no other sparse layout exists |
| SP-01-02 | Elementary functions of a series (exponential, logarithm, roots, trigonometric, hyperbolic, inverse trigonometric, error functions) | Mixed partial derivatives evaluated in arbitrary precision; univariate Taylor coefficients composed in exact arithmetic | Relative coefficient error at the level of rounding on the test set; refusal outside the domain | SP-01-01 | verified (stage A): `tests/test_differential_algebra.py`, class `TestElementaryFunctions`, against 40-digit mixed partials. `lgamma`, `digamma` and `trigamma` are refused on a series |
| SP-01-03 | Composition, differentiation, integration, substitution, evaluation, expansion about an arbitrary centre | Exact rational composition; derivative of the integral; refusal of a composition whose centres do not match | Exact equality in rational arithmetic | SP-01-01 | verified (stage A): `tests/test_differential_algebra.py`, classes `TestCalculus`, `TestEvaluationAndSubstitution`, `TestTaylorMaps` |
| SP-01-04 | Raw derivatives kept apart from Taylor coefficients; gradient, Hessian and derivative tensors of any order; directional derivatives | Comparison with first- and second-order differentiation already in the library and with analytic derivatives | Agreement to rounding; mixed partials symmetric by construction | SP-01-01 | verified (stage A): `tests/test_differential_algebra.py`, class `TestMixedDerivatives`; first and second order also against the forward mode of the library |
| SP-01-05 | Coefficient count `C(d+p, p)` monitored; refusal before allocation above a stated limit | Counts against binomial coefficients; a request above the limit raises before any coefficient is stored | The refusal names the count and the limit | SP-01-01 | verified (stage A): `tests/test_differential_algebra.py`, `TestMonomialBasis.test_size_guard_refuses_before_allocating` |
| SP-01-06 | Taylor coefficients of implicit solutions | Closed-form implicit functions | A series solution of `F(x, y(x)) = 0` equal to the closed form | SP-01-01 | proposed |
| SP-01-07 | Jet transport through fixed-step integrators, with counts and guards | Polynomial flows integrated exactly by the method; flows with closed-form state transition matrices | Coefficients equal the exact discrete flow | SP-01-01 | verified (stage B): `flow_expansion` for explicit Euler, Heun and the classical Runge-Kutta method on uniform, supplied and backward meshes, with the count of right-hand side evaluations; `tests/test_differential_algebra_flow.py`, classes `FlowOracleEqualityTests` (a stepper on exact rational polynomials written in the test file) and `FlowLinearClosedFormTests`. The guards are the size guard of the series and an arithmetic failure raised with the step named. What is expanded is the discrete flow; the discretization error is not bounded |
| SP-01-08 | Jet transport with step-size control | An integrator available in the lowest layer; step control on the constant term and on the coefficients compared | The stated tolerance is met on the constant term and the coefficient error is reported | SP-01-07, open item O-3 | partial (stage B): no step-size control was built. A mesh chosen beforehand can be supplied, and `flow_step_halving` reports the change of the coefficients of each degree when every step is halved, with a Richardson estimate that is labelled an estimate (`tests/test_differential_algebra_flow.py`, classes `FlowStepHalvingTests`, `FlowConvergenceTests`). Open item O-3 stays open |
| SP-01-09 | State transition tensors of order two and above | Closed forms for linear and polynomial systems; finite differences of lower-order tensors in arbitrary precision | Agreement to the stated tolerance; symmetry in the lower indices | SP-01-07 | verified (stage B): `FlowExpansion.state_transition_tensor` of any order up to the truncation order; `tests/test_differential_algebra_flow.py`, classes `FlowDerivativeReadoutTests` and `FlowFloatReferenceTests` (dense forward-mode Jacobian and Hessian of the same integrator; third order against differences at 50 digits) |
| SP-01-10 | Moments and samples of a Gaussian pushed through a polynomial map | Exact moments of polynomials by the Isserlis formula in rational arithmetic; Monte Carlo of the true map with its sampling error | Polynomial-map moments exact for the polynomial; the difference from the true map reported as truncation, not hidden | SP-01-07 | partial (stage B): `gaussian_monomial_moments` and `gaussian_moments_of_map` are exact for the polynomial and are checked against an independent sum over pairings up to degree six, closed forms and a seeded sample (`tests/test_differential_algebra_flow.py`, classes `GaussianMonomialMomentTests`, `GaussianMomentsOfMapTests`, `FlowMomentsEndToEndTests`). The moments of every lower truncation order are returned next to them as an indication; the difference from the true map is not estimated. No sampler was built: `propagate` evaluates the polynomial at a displacement |
| SP-01-11 | Automatic domain splitting with a stated criterion and conservation of probability mass | The masses of the subdomains sum to one in exact arithmetic for a box partition; a case where the unsplit map is known to fail | No mass is lost; the split count and the criterion value are reported | SP-01-10 | proposed (stage D) |
| SP-01-12 | Taylor models with remainder bounds | Enclosure of functions with known ranges; a remainder that is deliberately too small must be detected by the tests | Every sampled true value lies in the enclosure; the bound is labelled rigorous only if the arithmetic is | SP-01-01, open item O-4 | proposed (stage D) |
| SP-01-13 | Orbital and entry applications | Two-body closed forms, energy and angular momentum invariants | Stated per application | SP-01-07 to SP-01-11 | proposed (stages B and D) |

## Phase 2. Graph coloring and sparse differentiation

| ID | Objective and task | Verification requirement | Acceptance criterion | Depends on | Status |
|---|---|---|---|---|---|
| SP-02-01 | Sparsity pattern type: row and column sets, compressed index arrays, symmetric patterns, block patterns, intersection and adjacency graphs | Graphs built by brute force from the definition | Equality with the brute-force graphs on seeded patterns | none | verified (stage A): `tests/test_sparse_autodiff.py`, class `PatternTests` |
| SP-02-02 | Sparsity detection by dependency propagation, forward and reverse, first and second order; branch-dependent patterns flagged | Hand-derived patterns of the verification problems; a derivative that vanishes at the evaluation point must stay in the pattern | The detected pattern contains the true pattern on every problem; a pattern from a program with a data-dependent branch is marked local | SP-02-01 | verified (stage A): `tests/test_sparse_autodiff.py`, class `DetectionTests`. The second-order pattern is a superset in general and equal on the four test problems |
| SP-02-03 | User-supplied patterns, checked against detection | A supplied pattern that misses an entry is refused | Refusal names a missing entry | SP-02-01, SP-02-02 | verified (stage A): `tests/test_sparse_autodiff.py`, `test_supplied_pattern_is_checked` of `SparseJacobianTests` and `SparseHessianTests` |
| SP-02-04 | Colorings: greedy with natural, largest-first, smallest-last, incidence-degree and saturation-degree orders; column and row partitions; validators | Independent validators written from the definitions; exhaustive chromatic numbers on small graphs | Every coloring returned passes the independent validator; the count never exceeds the maximum degree plus one | SP-02-01 | verified (stage A): `tests/test_sparse_autodiff.py`, class `ColoringTests` |
| SP-02-05 | Compressed Jacobians by columns (forward), by rows (reverse) and by a row and column split; direct recovery | Analytic Jacobians of the verification problems in exact arithmetic | Recovered entries equal the analytic ones to rounding; the number of sweeps equals the number of colors | SP-02-04 | verified (stage A): `tests/test_sparse_autodiff.py`, classes `RecoveryTests` and `SparseJacobianTests`. The split moves at most eight long rows or columns; star bicoloring is not implemented |
| SP-02-06 | Compressed Hessians: star coloring with direct recovery, acyclic coloring with recovery by substitution | Analytic Hessians; independent star and acyclic validators | Recovered entries equal the analytic ones; both triangles present | SP-02-04 | verified (stage A): `tests/test_sparse_autodiff.py`, classes `RecoveryTests` and `SparseHessianTests`. Negative result: substitution returns small entries next to large ones with a relative error of order one |
| SP-02-07 | Strategy selection among forward, reverse, split, dense and matrix-free, with the reason stated | The counts of each strategy on the verification problems | The chosen strategy has the smallest predicted number of sweeps among those available, and the report says so | SP-02-05 | partial (stage A): the plan chooses among forward, reverse and split by the number of sweeps and states the alternatives and the reason (`tests/test_sparse_autodiff.py`, `RecoveryTests.test_plan_counts_and_choice`). Dense and matrix-free routes are not candidates of the plan, and the cost of one sweep is not weighed |
| SP-02-08 | Verification cases: diagonal, tridiagonal, banded, block diagonal, finite-difference operator, reaction-diffusion, shooting and trajectory constraints, sensor network | As above; the tridiagonal case at several sizes | Three directions for a tridiagonal Jacobian at every size tested | SP-02-05 | verified (stage A): the nine Jacobian and four Hessian problems of `tests/structure_oracles.py`; three tangents for the tridiagonal case at `n` = 3, 5, 50 and 400 (`tests/test_sparse_autodiff.py`, `test_number_of_sweeps_is_independent_of_the_size`) |
| SP-02-09 | Sparse derivatives in Gauss-Newton and Levenberg-Marquardt, constrained and interior-point solvers, Fisher information and design | The existing dense routes on shared cases | Same iterates to rounding, fewer sweeps, no dense matrix formed | SP-02-05, SP-02-06 | partial (stage B): providers of sparse Jacobians, Hessians and weighted constraint Hessians; `sparse_least_squares` on the matrix-free Levenberg-Marquardt solver and `sparse_derivative_problem` on the sparse interior-point method (`tests/test_sparse_derivative_solvers.py`: same iterates as the matrix-free route and as hand-written derivatives, the solution of the dense solver, no dense matrix formed, counts). The dense Gauss-Newton and Levenberg-Marquardt solvers, Fisher information and design were not touched |
| SP-02-10 | Comparison with an established coloring implementation | An external library | Color counts compared on shared matrices | SP-02-04 | NOT_RUN: no external coloring library is installed |

## Phase 3. State-space Gaussian processes and semiseparable matrices

| ID | Objective and task | Verification requirement | Acceptance criterion | Depends on | Status |
|---|---|---|---|---|---|
| SP-03-01 | State-space form of stationary kernels (Matern family, sums and products, periodic and quasi-periodic approximations with a stated order) | Kernel recovered from the stationary covariance and the transition matrix in arbitrary precision | Exact kernels equal the closed form; approximate ones report the approximation order | none | partial (stage B): Matern kernels of smoothness 1/2 to 13/2 with sums and products, exact (`tests/test_state_space_gp.py`, classes `TestMaternKernel`, `TestCombinedKernels`, against the Bessel form at 40 digits). Periodic and quasi-periodic kernels and the squared-exponential kernel have no exact finite-dimensional form and were not built |
| SP-03-02 | Continuous-to-discrete conversion and the stationary Lyapunov equation in `numerics.linalg` | Closed forms for first- and second-order systems; the block-exponential identity checked in rational arithmetic for nilpotent systems | Agreement to a stated tolerance; refusal when the covariance is not positive semidefinite | none | verified (stage B): `matrix_exponential`, `discretize_linear_sde`, `solve_continuous_lyapunov`, `stationary_covariance`, `lyapunov_residual` (`tests/test_semiseparable.py`, classes `TestMatrixExponential`, `TestDiscretization`, `TestLyapunov`). The exponential returns no error bound |
| SP-03-03 | Likelihood, prediction and smoothing in linear time with the existing filter | The dense Gaussian process on the same data | Log-likelihood and posterior moments agree with the dense route to a stated tolerance, at irregular spacing and with missing data | SP-03-01, SP-03-02 | verified (stage B), with one deviation: the filter and the smoother are written in the surrogate module, because the layer rule forbids importing `inverse.filtering` there (`tests/test_state_space_gp.py`, classes `TestLogLikelihood`, `TestPosterior`, `TestRefusals`, `TestMidSizeConsistency`; dense multiprecision reference and the dense Gaussian process of the library) |
| SP-03-04 | Banded and semiseparable operators: product, solve, determinant | Dense linear algebra in rational arithmetic | Exact in rational arithmetic; conditioning reported | none | partial (stage B): symmetric semiseparable-plus-diagonal matrices with product, `LDL'` factorization, solve, determinant, inertia and a lower bound of the condition number (`tests/test_semiseparable.py`, classes `TestSemiseparableEntries`, `TestSemiseparableFactorization`, `TestSemiseparableNumericalSingularity`, `TestSemiseparableConditioning`). No new banded operator was built, and nonsymmetric semiseparable matrices are not covered |
| SP-03-05 | Derivatives of the likelihood with respect to hyperparameters | Central differences in arbitrary precision; the dense analytic gradient | Agreement to a stated tolerance | SP-03-03 | verified (stage B): `state_space_gp_log_likelihood_gradient` by forward-mode differentiation of the filter (`tests/test_state_space_gp.py`, class `TestGradient`, against central differences) |

## Phase 4. Tensor trains

| ID | Objective and task | Verification requirement | Acceptance criterion | Depends on | Status |
|---|---|---|---|---|---|
| SP-04-01 | Format, contraction, addition, inner product, norm | Full tensors of small size in rational arithmetic | Exact agreement | none | proposed (stage C) |
| SP-04-02 | TT-SVD and rounding with a prescribed accuracy | The error bound of the truncation theorem; tensors of known rank | Error below the prescribed value; rank equals the known rank | SP-04-01 | proposed (stage C) |
| SP-04-03 | Cross approximation | Functions of known rank; a function without low rank, where the method must report failure | The stopping estimate is labelled an estimate; ineffective compression is reported | SP-04-01 | proposed (stage C) |
| SP-04-04 | Operators, quadrature, surrogates | Separable integrals with closed forms | Stated per item | SP-04-02, SP-04-03 | proposed (stage C) |
| SP-04-05 | Tensorized inference and sampling | Low-dimensional posteriors with closed forms; positivity of a density stated only when the representation guarantees it | Stated per item | SP-04-03 | proposed (stage D) |

## Phase 5. Hierarchical matrices and fast multipole methods

| ID | Objective and task | Verification requirement | Acceptance criterion | Depends on | Status |
|---|---|---|---|---|---|
| SP-05-01 | Cluster trees and admissibility | Every index pair is covered exactly once (exhaustive on small sets) | Partition property holds | none | proposed (stage C) |
| SP-05-02 | Low-rank blocks by cross approximation and by a truncated SVD | Dense blocks; the Frobenius error measured, not assumed | Measured error below the request, or a report that it was not reached | none | proposed (stage C) |
| SP-05-03 | Hierarchical formats with product and transpose product | The dense matrix; the adjoint identity | Stated tolerance; transpose consistent | SP-05-01, SP-05-02 | proposed (stage C) |
| SP-05-04 | Solves and determinants for selected formats | Dense factorization | Stated tolerance; loss of definiteness detected, never repaired silently | SP-05-03 | proposed (stage D) |
| SP-05-05 | Fast multipole method | Direct summation | Stated tolerance | SP-05-01 | proposed (stage E) |

## Phase 6. Factor graphs

| ID | Objective and task | Verification requirement | Acceptance criterion | Depends on | Status |
|---|---|---|---|---|---|
| SP-06-01 | Graph, variables, factors, noise models | The joint density evaluated by hand on small graphs | Exact agreement | none | proposed (stage D) |
| SP-06-02 | Sparse linearization and batch optimization | The dense normal equations; the Kalman smoother on a chain | Same estimate and covariance on a linear chain | SP-02-05, SP-06-01 | proposed (stage D) |
| SP-06-03 | Elimination, Bayes tree, incremental and fixed-lag updates | The batch solution after every update | Agreement to a stated tolerance; a claim of convergence only when the batch residual supports it | SP-06-02 | proposed (stage D) |
| SP-06-04 | Marginal covariances and gauge freedom | The dense inverse; a graph with a known null space | The null space is reported, not regularized away | SP-06-02 | proposed (stage D) |

## Phases 7 to 14

| ID | Objective and task | Acceptance criterion | Depends on | Status |
|---|---|---|---|---|
| SP-07-01 | Sparse patterns of high-order derivative tensors (7.1) | Stated when started | SP-01-04, SP-02-02 | proposed |
| SP-07-02 | Polynomial maps in tensor-train form (7.2) | Stated when started | SP-01-07, SP-04-03 | proposed (stage E) |
| SP-07-03 | Gaussian process factors (7.3) | The dense Gaussian process posterior on a chain | SP-03-03, SP-06-02 | proposed (stage E) |
| SP-07-04 | Hierarchical covariance in Bayesian inversion (7.4) | The dense posterior | SP-05-03 | proposed (stage D) |
| SP-07-05 | Interoperability with the Fourier infrastructure (7.5) | Agreement on regular grids | Fourier infrastructure | proposed; depends on work outside this programme |
| SP-08-01 | Adaptive nonlinear uncertainty propagation (research) | The success criteria of 8.7, including the cases where it fails | SP-01-11, SP-01-12 | proposed (stage E) |
| SP-09-01 | Precision escalation, conditioning records, error propagation between modules | Each new module that states an error does so through `NumericalEvidence` | `numerics.evidence` | proposed; no stage A function returns the record |
| SP-10-01 | Formal proofs of the algebraic statements the code relies on | A Lean file checked by `formal/check.sh` without `sorry` | none | not done in stage A: no Lean file was added |
| SP-11-01 | Mutants for each defect class of phase 11 | Killed by tests named in `tools/mutation_check.py` | each implementation | partial: 32 mutants of stage A and 38 of stage B, all killed (`--only structure_`); the classes of stages C to E have no object yet |
| SP-12-01 | Benchmarks A to G | Measured values with hardware, precision and thread count, or `NOT_RUN` | each implementation | A to C measured in stage B on a loaded machine, with the hardware, the interpreter and the load stated; D to G `NOT_RUN` |
| SP-13-01 | Application laboratories | Stated when started | stages B to D | proposed |
| SP-14-01 | Teaching chapters | Stated when started | each implementation | proposed |

## Benchmark requirements

| Benchmark | Quantity that must be measured | Baseline | State |
|---|---|---|---|
| A, nonlinear uncertainty propagation | Map construction cost, cost per sample, the sample count that amortizes the map, error against direct integration | Direct integration of every sample | measured (stage B) on a two-state Duffing oscillator, on a loaded machine: [stage-b-report.md](stage-b-report.md), section 5. Larger state dimensions: `NOT_RUN` |
| B, sparse derivatives | Number of sweeps, colors, pattern and coloring cost, recovery cost, error | Dense forward and reverse Jacobians | measured (stage B) for a tridiagonal residual against the dense forward mode and inside three least-squares solvers, on a loaded machine: [stage-b-report.md](stage-b-report.md), section 5. `NOT_RUN`: memory, the separate cost of pattern, coloring and recovery, the dense reverse mode |
| C, long time series Gaussian processes | Likelihood and posterior agreement, time, memory | Dense Gaussian process | measured (stage B) for the likelihood up to 4000 observations (dense up to 400), on a loaded machine: [stage-b-report.md](stage-b-report.md), section 5. The posterior was compared in the tests and not timed |
| D, tensor approximation | Ranks, error, detection of ineffective compression | Full tensor where it fits | `NOT_RUN` |
| E, spatial covariance | Product and solve cost, error | Dense covariance, randomized low rank, transform-based operators | `NOT_RUN`; the transform baseline depends on the Fourier infrastructure |
| F, incremental orbit determination | Estimate and covariance agreement, cost per update | Batch least squares, Kalman filter | `NOT_RUN` |
| G, integrated method | The criteria of 8.7 | Established alternatives, with ablations | `NOT_RUN` |

## Open items

Decisions that are not settled and on which later rows depend.

| ID | Question | Why it is open |
|---|---|---|
| O-1 | Should the truncated series be re-exported from `uncertis.numerics`? | The package is importable as `uncertis.numerics.differential_algebra`; re-export enlarges the namespace of a stable area with experimental names |
| O-2 | Which bidirectional compression should be offered beyond the row and column split? | Star bicoloring gives fewer sweeps on some patterns and needs a recovery routine of its own; the split is exact and simple |
| O-3 | Where does an adaptive integrator for jet transport live? | The existing one is in `uncertis.inverse`, above `uncertis.numerics` |
| O-4 | Which interval arithmetic carries the remainder of a Taylor model? | The existing `Interval` is in `uncertis.uq` and is not rigorous for elementary functions; a rigorous bound needs directed rounding of every operation of the polynomial part as well |
| O-5 | Are sparse derivative tensors of order three and above worth their bookkeeping? | Unknown until a consumer of stage B asks for them |

## Open research questions

These are questions, not results. Nothing in the programme is claimed to be
new; each would need a literature search of its own before such a claim.

1. Can a truncation indicator computed from the highest-order coefficients of
   a polynomial flow map be turned into a bound of the error of a propagated
   moment, rather than a heuristic for splitting?
2. For a Gaussian input, how does a directional cubature rule aligned with
   the dominant nonlinearity compare with moments computed exactly from a
   polynomial map of the same cost?
3. When a polynomial map is stored in tensor-train form, which truncation
   (polynomial order or tensor rank) dominates the error of a propagated
   distribution, and can the two be balanced adaptively?
4. Can the sparsity pattern of a third-order derivative tensor be colored so
   that it is recovered from fewer than `C(n + 2, 3)` directions in a way
   that pays for its bookkeeping at the sizes this library targets?
5. Under which conditions does a Gaussian process factor in state-space form
   keep the fill of an incremental factorization bounded?
