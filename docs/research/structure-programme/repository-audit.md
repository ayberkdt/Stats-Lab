# Repository audit for the structure-exploiting computation programme

Date of the audit: 2026-12-08. Checkout: the commit that registers the
mutants of ADR-0499 and ADR-0500 (463 decision records in `docs/adr`, the
last one ADR-0498; 523 registered mutants in `tools/mutation_check.py`; 164
findings in `docs/research/numerical-assurance-ledger.json`; 33 Lean files in
`formal/StatsLabFormal`).

## How to read this record

Status classes, as the programme defines them:

| Class | Meaning |
|---|---|
| V | Already implemented and verified |
| I | Already implemented but insufficiently verified |
| P | Partially implemented |
| R | Implemented only for a restricted mathematical problem |
| M | Missing |
| E | Experimental |
| N | Inapplicable to current architectural requirements |

Evidence levels:

| Level | Meaning |
|---|---|
| 1 | The source was read for this audit, in full or in the parts named |
| 2 | The module was read in an inventory pass (public interface, docstrings, selected bodies) and the definitions named were located again by a deterministic pattern check; a statement about behaviour at this level was not re-checked line by line |
| 3 | Pattern search over `src/uncertis` only; evidence that a name is absent or present, not that a capability is |

What this audit did not do: it did not run the tests of the existing modules,
and it did not read every test body. "Verified" (class V) therefore means
that the test files of the capability use references independent of the code
(exact rational arithmetic, closed forms, published values, another
implementation) according to their names, headers and the bodies that were
read. The count of registered mutants is given next to each capability; a
count of zero means that no test of the capability has been shown to detect
a planted defect.

## Part A. Capabilities the programme asks to be identified

| ID | Capability | What exists (file under `src/uncertis`) | Limits found | Mutants | Level | Class |
|---|---|---|---|---|---|---|
| A-01 | Forward and reverse automatic differentiation | `numerics/autodiff/forward.py`: `Dual` with a vector of tangents, the `admath` function namespace, drivers `value_and_gradient`, `gradient`, `derivative`, `jacobian`. `numerics/autodiff/reverse.py`: a tape, `ReverseVariable`, `vector_jacobian_product`, `reverse_jacobian`. Tests: `tests/test_autodiff.py`, `tests/test_reverse_autodiff.py`, `tests/test_assurance_cov_autodiff_forward.py`, `tests/test_assurance_cov_autodiff_reverse.py`, `tests/test_assurance_autodiff_tails.py` | Programs must be written with arithmetic operators and `admath`; a Jacobian costs one tangent per input (forward) or one sweep per output (reverse), whatever its sparsity | forward 2, reverse 2 | 1 | V |
| A-02 | Higher-order automatic differentiation | Nested `Dual` gives second derivatives (`value_gradient_and_hessian`, `hessian` in `forward.py`; `reverse_value_gradient_and_hessian`, forward-over-reverse, in `reverse.py`). A private second-order jet recurrence for `tanh` layers exists in `uq/surrogates/physics_informed.py` ([EQ-SUR-PIML-001]) | No driver above order two, no Taylor mode, no mixed partials of order three or more; `trigamma` of a `Dual` is refused | (see A-01) | 1 | P |
| A-03 | Jacobian-vector products | `numerics/autodiff/products.py`: `jacobian_vector_product` (one forward tangent) | One direction per call | 0 for `products.py` | 1 | E |
| A-04 | Vector-Jacobian products | `products.py`: `value_and_vjp` (one reverse sweep) | One direction per call | 0 | 1 | E |
| A-05 | Hessian-vector products | `products.py`: `value_and_hvp`; `reverse.py`: `hessian_vector_product`; provider records in `numerics/autodiff/capabilities.py` (`ProductProvider`, `dot_test`, `symmetry_test`) | Newton-CG takes a caller's product; no solver assembles a Hessian from products | capabilities 3 | 1 | E |
| A-06 | Sparse matrix representations | `numerics/linalg/sparse.py`: immutable `CSRMatrix`, `CSCMatrix`, `COOBuilder`, `from_triplets` with an explicit-zero policy, `sparse_kron`, `sparse_add`, Poisson stencils | No pattern-only object, no sparse-times-sparse product, no banded or block type | 2 | 2 | V |
| A-07 | Sparse Cholesky and LDL' | `numerics/linalg/sparse_factorization.py`: `reverse_cuthill_mckee`, `minimum_degree_ordering`, `elimination_tree`, `sparse_cholesky`, `sparse_ldl_quasidefinite` | The LDL' factorization uses a static ordering without pivoting and so covers quasi-definite matrices only; no nested dissection, no approximate minimum degree; no selected inverse | 2 | 2 | V (Cholesky), R (LDL') |
| A-08 | Sparse LU | `numerics/linalg/sparse_lu.py`: `sparse_lu_factor` (left-looking, threshold partial pivoting), `structural_rank` | Refuses rather than regularizes | 1 | 2 | V |
| A-09 | Matrix-free linear operators | `numerics/linalg/operators.py`: the `LinearOperator` protocol, leaf and combinator classes, `CountingOperator`, `adjoint_test`, `Convolution1DOperator` | No Kronecker, banded, low-rank, hierarchical or tensor-structured operator class in `numerics.linalg` | 0 | 2 | V |
| A-10 | Krylov solvers | `numerics/linalg/krylov.py` (`cgls`, `lsqr`, `lsmr`, `conjugate_gradient`, `lanczos_eigenpairs`), `gmres.py`, `minres.py`, `minres_qlp.py` | No BiCGSTAB, QMR or Chebyshev iteration (pattern search) | krylov 0, gmres 1, minres 0, minres_qlp 2 | 2 | V |
| A-11 | Randomized SVD | `numerics/linalg/krylov.py`: `randomized_svd` | The test read compares with the library's own SVD, not with an independent reference | 0 | 2 | I |
| A-12 | Low-rank matrix approximations | `LowRankPlusDiagonalCovariance` (`numerics/linalg/covariance_like.py`), `randomized_svd`, the range basis of the deflated trace estimator | No adaptive cross approximation, interpolative decomposition or Nystrom approximation in `numerics.linalg`; a pivoted Cholesky factorization is used privately in `engineering/risk/regions/polytope_lot_*.py` | 0 | 2 | P |
| A-13 | Stochastic trace estimation | `hutchinson_trace` (`krylov.py`), `numerics/linalg/deflated_trace.py`, `stochastic_lanczos_logdet` (`numerics/linalg/stochastic_quadrature.py`) | Estimates carry statistical error, not bounds | 0 | 2 | E |
| A-14 | Algebraic multigrid | `numerics/linalg/amg.py`: `smoothed_aggregation_amg` | Smoothed aggregation only | 0 | 2 | E |
| A-15 | ODE sensitivities | `numerics/ode/event_sensitivity.py` (`rk4_state_sensitivity`, `rk4_event_sensitivity`), `numerics/ode/event_reset.py`, `inverse/adjoint/ode.py` (`ODEForwardModel`, tangent from user Jacobians), a first-order state transition matrix of the two-body problem in `inverse/benchmarks/orbit.py` | Discrete sensitivities of classical RK4 only, first order only, real inputs only; no second-order state transition tensor anywhere | 0 for the `numerics/ode` sensitivity modules | 2 | R |
| A-16 | Discrete and continuous adjoints | `numerics/ode/adjoint.py` (`rk4_adjoint_gradient`, checkpointing), `numerics/ode/event_adjoint.py`, `inverse/adjoint/adaptive.py` (`adaptive_adjoint_gradient` on a frozen mesh), `inverse/adjoint/reduced.py` | Discrete adjoints only; no continuous adjoint | adjoint 0, reduced 2 | 2 | P |
| A-17 | Adaptive ODE integration | `inverse/adjoint/adaptive.py`: Bogacki-Shampine 3(2) and Dormand-Prince 5(4) pairs with rational coefficients, `adaptive_integrate` | No dense output and no events; the integrator lives in `uncertis.inverse` (a higher layer than `uncertis.numerics`), so code in `numerics` cannot import it; `numerics/ode/fixed_step.py` has fixed steps only | 6 | 2 | P |
| A-18 | Gaussian process regression | `uq/surrogates/gaussian_process.py` (squared exponential, Matern 3/2 and 5/2, dense Cholesky, analytic gradient), `gp_advanced.py` (further kernels, sums and products, derivative observations, sparse approximations, multi-output), `gp_bayes.py` | Dense cubic cost in the number of points; the module text says a nugget is never enlarged while the fit enlarges it with a `GaussianProcessJitterWarning` (the text and the code differ) | gaussian_process 1, gp_bayes 19 | 2 | V |
| A-19 | Kalman filtering and smoothing | `inverse/filtering/kalman.py` and `inverse/filtering/state_space*.py`: Joseph-form update, missing observations, Rauch-Tung-Striebel smoother, steady-state Riccati, exact dual-number score | The core filter is time-invariant; no square-root or UD form | kalman 5 | 2 | V |
| A-20 | Ensemble filtering | `inverse/ensemble/`, `inverse/assimilation/`: stochastic ensemble Kalman filter, the transform and adjustment square-root filters (`inverse/assimilation/square_root.py`), local transform filter, ES-MDA, ensemble Kalman inversion and variants, fixed-lag ensemble smoother | Test bodies were not read for this record | 0 | 2 | I |
| A-21 | Covariance operators | `numerics/linalg/covariance_operators.py`, `covariance_like.py`, `covariance_preconditioner.py`; `measurement/inference/structured_covariance.py` (`SymmetricToeplitz`) | No hierarchical, semiseparable or tensor-structured covariance | 0 | 2 | E |
| A-22 | Gaussian random fields | `stats/processes/random_fields.py` (Nystrom Karhunen-Loeve by a Jacobi eigensolver, exact modes of the exponential kernel), `inverse/function_space/subspaces.py` (`WhittleMaternPrior1D`, `matern_covariance`), `inverse/function_space/representation.py` (`SpectralGaussianPrior`) | The Nystrom route is dense (documented as practical to about 150 nodes); the Whittle-Matern prior is one-dimensional with integer smoothness; no circulant-embedding sampler (it belongs to the Fourier infrastructure) | 0 | 2 | R |
| A-23 | Polynomial chaos | `uq/surrogates/polynomial_chaos.py` (Hermite and Legendre, regression by Householder QR, analytic Sobol indices, `multi_indices`), `sparse_chaos.py` (least-angle regression, orthogonal matching pursuit) | No projection (quadrature) route, no other families; the coefficient array is dense in the chosen index set | not counted | 2 | R |
| A-24 | Cubature and quadrature | `numerics/quadrature/` (adaptive Gauss-Kronrod, double-exponential rules), spherical-radial cubature of degrees 3, 5, 7 and 9, positive-weight rules (`measurement/estimation/positive_cubature.py`), the directional rule (`directional_cubature.py`) and its orbital wrapper (`engineering/aerospace/orbit_uncertainty.py`) | Gauss-Hermite and Gauss-Legendre nodes are built separately in several modules; Gaussian moments are a private helper (`_gaussian_moment`), there is no shared Isserlis routine | directional 1, positive 0 | 2 | V |
| A-25 | Bayesian inverse problems | `inverse/gaussian/` (linear-Gaussian posterior, Laplace), `inverse/sampling/`, `inverse/function_space/` (likelihood-informed subspaces, matrix-free posterior) | Hessians reach the constrained solvers only when the caller supplies them | several modules 0 | 2 | V |
| A-26 | Interval arithmetic | `uq/pbox/intervals.py`: `Interval` with outward rounding by `math.nextafter` | The elementary functions are widened by a fixed number of units in the last place and are documented as not proved; the class lives in `uncertis.uq`, above `uncertis.numerics` | not counted | 2 | R |
| A-27 | Probability boxes | `uq/pbox/`: `PBox`, sums and products, Frechet bounds, quotients | None relevant to this programme | not counted | 2 | V |
| A-28 | Sensor placement | `measurement/design/optimal/heat_flux_sensors.py` (`greedy_sensor_selection`, `exhaustive_sensor_selection`), `goal_sensors.py` (`greedy_goal_sensor_design`) | Selection among listed candidates; dense linear algebra | 0 | 2 | R |
| A-29 | Optimal experimental design | `measurement/design/optimal/classical.py` (D, A, E and I criteria, equivalence-theorem check, multiplicative and Fedorov-Wynn algorithms, point exchange), `linear.py`, `linear_robust.py`, `measurement/design/bayesian/` (expected information gain) | Fisher information is assembled from dense Jacobians, except the matrix-free trace of `measurement/design/information/fisher_trace.py` | classical 18, linear 4, others 0 | 2 | V |
| A-30 | Identifiability analysis | `inverse/identification/profile.py`, `profile_2d.py` (profile likelihood), `inverse/nonlinear/calibration.py` (`fisher_identifiability`), `inverse/linear/spectral.py` | Practical identifiability only; no gauge analysis of a graph of constraints | 0 | 2 | V |
| A-31 | `NumericalEvidence` | `numerics/evidence.py`: the record, with error kinds `rigorous_bound`, `estimated`, `empirical`, `not_available` and statuses `bounded`, `checked`, `estimated`, `limit_reached`; three functions return it (`numerics/checked.py`, `numerics/optimize/least_squares/checked.py`, `stats/distributions/location_scale/_checked_tail.py`) | Provisional interface (ADR-0493); the module text still says no function returns it | not counted | 2 | E |
| A-32 | Numerical assurance programme | ADR-0481 policy, `tools/mutation_check.py` (523 mutants), `tools/assurance_ledger.py`, `docs/research/numerical-assurance-ledger.json` (164 findings), `docs/research/numerical-assurance-progress.md` | The progress record and the evidence dossier quote 287 mutants and 144 findings, which the checkout no longer matches | n/a | 2 | V |
| A-33 | Lean verification | `formal/StatsLabFormal/` (33 files), `formal/check.sh`, `formal/AxiomAudit.lean`, `tools/build_proof_matrix.py` (91 rows) | No result on formal power series, graph coloring, Schur complements or elimination | n/a | 2 | V |

## Part B. Capabilities the programme proposes

The searches of level 3 found no implementation, in `src/uncertis` outside
the new package, of: graph coloring, a sparsity-pattern type, sparsity
detection, truncated power series or jet transport, Taylor models, tensor
trains, hierarchical or semiseparable matrices, adaptive cross approximation,
multipole or tree codes, spatial trees, factor graphs or Bayes trees, a
Lyapunov solver, a universal-variable Kepler propagator, a restricted
three-body model, a state transition tensor, affine arithmetic. The words
"Taylor model" occur in `numerics/optimize/manifold/trust_region.py` and
`uq/gum/propagation.py` in the sense of a first- or second-order expansion,
not of a polynomial with a remainder bound.

| ID | Proposed capability (phase) | Nearest existing code | Class | Stage |
|---|---|---|---|---|
| B-01 | Truncated multivariate power series algebra (1.2) | None; `multi_indices` in `uq/surrogates/polynomial_chaos.py` enumerates the same index sets | M | A |
| B-02 | Derivatives of arbitrary order and mixed partials (1.3) | Second order by nested `Dual` (A-02) | P | A |
| B-03 | Jet transport through an integrator (1.4) | `numerics/ode/fixed_step.py` performs plain arithmetic on the state: a truncated series was passed through `integrate_fixed_step` (classical RK4, 20 steps) and its first-order coefficients equalled the forward-mode Jacobian of the same flow exactly; `integrate_to_event` converts the state to `float` | M | B |
| B-04 | Higher-order state transition tensors (1.5) | First-order matrices only (A-15) | M | B |
| B-05 | Nonlinear moment propagation from a polynomial map (1.6) | Cubature rules and Gaussian mixtures (A-24, `inverse/filtering/gaussian_mixture.py`) | M | B |
| B-06 | Automatic domain splitting (1.7) | Recursive splitting of Gaussian mixtures in `inverse/filtering/gaussian_mixture.py` (a different criterion and object) | M | D |
| B-07 | Taylor models with validated remainders (1.8) | `Interval` (A-26), not rigorous for elementary functions and in a higher layer | M | D |
| B-08 | Orbital and reentry dynamics for the applications (1.9) | Two-body dynamics inside a benchmark model (`inverse/benchmarks/orbit.py`); entry and ascent models with `float`-only right-hand sides | R | B |
| B-09 | Sparsity pattern representations (2.2) | Index arrays inside `CSRMatrix` (A-06) | M | A |
| B-10 | Automatic sparsity detection (2.3) | None | M | A |
| B-11 | Coloring and compressed Jacobians (2.4) | None | M | A |
| B-12 | Sparse Hessians by coloring (2.5) | Dense Hessians (A-02), products (A-05) | M | A |
| B-13 | Sparse derivatives inside the solvers (2.6) | Dense Levenberg-Marquardt with a central-difference Jacobian; matrix-free least squares by products (`numerics/optimize/least_squares/operator_least_squares.py`); the sparse interior-point method takes caller-built sparse matrices (`numerics/optimize/constrained/interior_point_sparse.py`) | P | B |
| B-14 | State-space form of stationary kernels (3.2) | `matern_state_space` for half-integer smoothness 1/2, 3/2, 5/2 in `uq/surrogates/latent_force.py` | R | B |
| B-15 | Continuous-to-discrete conversion (3.3) | A private block-exponential routine `_discretize` and a private `_expm` in `latent_force.py`; closed forms in three engineering modules | R | B |
| B-16 | Linear-time Gaussian process inference (3.4) | Kalman filter and smoother (A-19) and the state-space likelihood of the latent force model | P | B |
| B-17 | Semiseparable operators (3.5) | A tridiagonal factorization in `inverse/forward/elliptic.py` | M | B |
| B-18 | Hyperparameter derivatives of the state-space likelihood (3.6) | Exact dual-number Kalman score (`inverse/filtering/state_space_dual_derivatives.py`) | P | B |
| B-19 | Tensor-train format, TT-SVD, rounding, cross approximation, operators (4.2 to 4.6) | None; `sparse_kron` builds explicit Kronecker products | M | C |
| B-20 | High-dimensional quadrature and tensorized inference and surrogates (4.7 to 4.9) | Sparse grids and quasi-Monte Carlo, polynomial chaos (A-23), triangular transport maps (`inverse/sampling/transport_maps.py`) | M | C, D |
| B-21 | Cluster trees and admissibility (5.2) | None | M | C |
| B-22 | Low-rank block approximation by cross approximation or interpolation (5.3) | `randomized_svd` (A-11) | P | C |
| B-23 | Hierarchical matrix formats and arithmetic (5.4 to 5.6) | None | M | C |
| B-24 | Fast multipole method (5.7) | None | M | E |
| B-25 | Hierarchical covariance in Gaussian process and inverse problems (5.8, 5.9) | Dense kernels (A-18), matrix-free posterior operators (A-25), trace and log-determinant estimators (A-13) | M | D |
| B-26 | Factor graph representation and factors (6.2, 6.3) | None | M | D |
| B-27 | Sparse linearization and batch optimization of a graph (6.4, 6.5) | Sparse factorizations (A-07, A-08), least-squares solvers | P | D |
| B-28 | Variable elimination and Bayes trees, incremental and fixed-lag inference (6.6 to 6.8) | `elimination_tree` (A-07); a fixed-lag ensemble smoother (A-20) | M | D |
| B-29 | Marginal covariances and gauge analysis of a graph (6.9) | No selected inverse of a sparse factor | M | D |
| B-30 | Precision escalation and conditioning records across modules (9.1 to 9.3) | `NumericalEvidence` and three checked functions (A-31) | P | every stage |

## Observations outside the scope of this programme

They are recorded and not acted on here.

1. `uq/surrogates/gaussian_process.py`: the module text says a nugget "raises
   a clear error instead of being enlarged"; the fit enlarges it and emits
   `GaussianProcessJitterWarning` (A-18).
2. `numerics/evidence.py`: the module text says no existing function returns
   the record; three do (A-31).
3. `docs/research/numerical-assurance-progress.md` and
   `docs/research/evidence-dossier.md` quote 287 mutants and 144 findings;
   the checkout has 523 and 164 (A-32).
4. `docs/research/orbital-directional-cubature/README.md` names a module
   `uncertis.engineering.aerospace.collision_probability`; the routine is in
   `engineering/aerospace/conjunction.py`.
5. Gauss-Hermite and Gauss-Legendre rules are constructed independently in
   several modules (A-24).
6. ADR-0499 and ADR-0500 are cited by the mutant list and have no file in
   `docs/adr` in this checkout.
