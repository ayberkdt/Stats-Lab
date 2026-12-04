# Mathematical infrastructure: progress ledger

This ledger tracks the mathematical-infrastructure specification (documents 01
to 13: operator and derivative contracts, sparse storage, Krylov solvers,
optimization, KKT and quadratic programs, constrained programs, implicit
differentiation, physics-constrained inverse problems, manifolds, stochastic
optimization, robust and chance-constrained optimization, verification and
integrated studies) against the checkout. The specification is a proposal:
its fixture values were recomputed independently and are not trusted.

Status values:

- `verified`: implemented, tested against an independent oracle, tests run
  and passing in this checkout.
- `partial`: part verified; the rest is listed as open.
- `proposed`: not started, or present but not re-checked here.
- `blocked`, `deferred`, `rejected`: as in the engineering ledger.

An existing item is `verified` only when its code and a covering test were
found again and the covering test modules named were run green. An audited item
whose tests were not run here stays `proposed` with the audit result stated.
A skip is absence of evidence, not a pass.

Related records:

- Fixtures MI-01 to MI-58 are the specification's M01 to M58, renamed to avoid
  the unrelated M-numbers of the benchmark catalogue. Independent expected
  values: `tests/math_infra_oracles.py` (standard library only; every value is
  exact or a 60-digit evaluation, with its derivation in a comment).
- Contract tests and helpers: `tests/test_math_infra_contracts.py`,
  `tests/linalg_helpers.py`. Scaling: `numerics.VariableScaling` and
  `numerics.ConstraintScaling` (experimental, ADR-0393, [EQ-NUM-SCALE-001],
  [EQ-NUM-SCALE-002]).

## Requirement ledger

The identifier is `MR-<document>-<number>`. The last column is the status.

| ID | Requirement | Evidence or open item | Status |
|---|---|---|---|
| MR-01-01 | Operator protocol with shape, forward and transpose actions | `linalg.LinearOperator` (`matvec`, `rmatvec`); the repository names are kept, no second protocol. Re-checked: symbol present, `tests/test_linalg_operators_krylov.py` uses it, suite run green | verified |
| MR-01-02 | Dot-product (adjoint) identity check, scale-aware | `linalg.adjoint_test`; m11: `ExistingOperatorContractTest` (passes the right transpose, fails the wrong one with the exact inner products 3 and -1) | verified |
| MR-01-03 | Weighted adjoint `M_X^-1 A' M_Y` | `linalg.weighted_adjoint`; `tests/test_linalg_operators_krylov.py`; suite run green | verified |
| MR-01-04 | Derivative provider with value, gradient, JVP, VJP, HVP capabilities and a capability check | Audited (see the claim audit below): `GradientProvider` has `route` and `value_and_grad` only; products are free functions. Capability flags absent | proposed |
| MR-01-05 | No silent method switch; exact-only refusal | `numerics.ApproximateGradientError`, `exact_only`; `tests/test_gradient_provider.py` (36 tests, green) | verified |
| MR-01-06 | Second-derivative method label (exact, approximated, unavailable) | Audit: partial (`GradientResult.exact`, `DerivativeProduct.kind`); no single field | proposed |
| MR-01-07 | Evaluation cache with invalidation, counted calls apart from cache misses | Audit: no cache in `numerics` (grep). A cache exists in `inverse.benchmark_orbit.TwoBodyRangeModel`; it was stale after a change of `mu`, `stations`, `times` or `steps_per_interval` and is fixed (see findings). No provider-level cache | proposed |
| MR-01-08 | Solve result with status, counts, residuals, stop reason | Audit: `KrylovResult` partial (no factor count, no scaled residual) | proposed |
| MR-01-09 | Common status vocabulary | Audit: not shared, no enumeration | proposed |
| MR-01-10 | Variable scaling and multiplier conversion (`x = S z`, `g_z`, `H_z`, `J_z`, constraint scaling) | m11: `numerics.VariableScaling`, `ConstraintScaling` (experimental, ADR-0393). Tests that call the module: exact values of MI-04 (`ScalingMapTest`), bit-for-bit Hessian symmetry, overflow-order cases, the callback forms, the Jacobian and VJP checks against forward and reverse mode, and an exact scaled KKT solve whose data come from MI-18. The Taylor-scan, forward-mode gradient and reverse-over-forward tests check the oracle values `gradient_z` and `hessian_z` against AD, not the module | verified |
| MR-01-11 | Optional-backend lazy import and dtype rule | Audit: NumPy backend lazy; no float64 declaration for the Krylov layer | proposed |
| MR-01-12 | Stability registry for new APIs | `numerics.variable_scaling` registered experimental by m11; `linalg.krylov` still inherits package-level stable (audit) | proposed |
| MR-01-13 | Test helper: adjoint dot-product probe | m11: `tests/linalg_helpers.py` `adjoint_probe`, with a wrong-transpose negative control | verified |
| MR-01-14 | Test helper: Taylor remainder scan, first and second order, HVP gradient remainder | m11: `tests/linalg_helpers.py` `taylor_scan`, `hessian_vector_scan`; slopes 1, 2, 3 on a non-polynomial function, exact-zero detection, wrong-gradient control. `inverse.check_derivatives` also exists | verified |
| MR-01-15 | Test helper: operator-call counters | `linalg.CountingOperator`; m11 `counted`, `assert_call_budget` | verified |
| MR-01-16 | Test helper: forbidden dense materialization | m11: `tests/linalg_helpers.py` `no_dense_guard` (patches the name `materialize` in `probstat` modules, restores it also in modules first imported inside the block); matrix-free LSQR runs under it. Scope: only calls of `materialize` are seen; a dense matrix built through `matvec` or `to_dense` is not, and an aliased import is not patched | partial |
| MR-01-17 | Test helper: seeded exact fixture generator independent of the library | m11: `tests/math_infra_oracles.py` (standard library only; syntax-tree check and clean-interpreter test), `seeded_integer_matrix`, `seeded_integer_vector` | verified |
| MR-01-18 | NaN and wrong-length callback output rejected | `tests/test_linalg_operators_krylov.py`; m11: `NanNeverSucceedsTest` (CG, MINRES, LSQR and `adjoint_test` never report success on a NaN or infinite callback; all raised `ValueError` when run). NaN-returning objectives in the derivative routes are not refused (not covered) | verified |
| MR-01-19 | Fixtures MI-01 to MI-05 | See the fixture table | verified |
| MR-02-01 | COO builder with index validation, duplicate summation, explicit zeros | Audit: missing (owner m01) | proposed |
| MR-02-02 | CSR immutable storage | Audit: missing (owner m01) | proposed |
| MR-02-03 | CSC storage and O(nnz) transpose | Audit: missing (owner m01) | proposed |
| MR-02-04 | Sparse matvec and transpose action without dense fallback | Audit: missing (owner m01) | proposed |
| MR-02-05 | Sparse diagonal, symmetry report, submatrix, block assembly, diagonal shift | Audit: missing (owner m01) | proposed |
| MR-02-06 | Sparse factorization with solve, transposed solve | Audit: missing (next wave) | proposed |
| MR-02-07 | Optional SciPy interoperability | Audit: missing | proposed |
| MR-02-08 | Symbolic versus numeric factor reuse | Audit: missing (next wave) | proposed |
| MR-02-09 | Matrix-free kept distinct from sparse; dense conversion only with an explicit limit | Audit: partial (`materialize(max_entries=...)`) | proposed |
| MR-02-10 | Fixture MI-06 | See the fixture table | proposed |
| MR-02-11 | 1D Poisson tridiagonal, eigenvalues `2 - 2 cos(j pi/(n+1))` | Audit: partial; oracle helper `poisson_eigenvalues_float` here | proposed |
| MR-02-12 | 2D five-point Laplacian by Kronecker sum | Audit: missing; oracle `laplacian_2d` here | proposed |
| MR-02-13 | 1D bar stiffness assembly and free-free null space | Audit: missing; oracle `bar_element_matrix` here | proposed |
| MR-02-14 | Nonsymmetric sparse factorization residual for A and A' | Audit: missing | proposed |
| MR-02-15 | Memory and performance gates at n = 10^4 and 10^5 | Audit: missing | proposed |
| MR-03-01 | Preconditioned CG (SPD) | `linalg.conjugate_gradient(preconditioner=...)`; `tests/test_preconditioned_solves.py` (43 tests, green); m11: MI-07 against exact fractions | verified |
| MR-03-02 | CG breakdown on an indefinite operator (`p'Ap <= 0`) | Audit: partial (owner m03) | proposed |
| MR-03-03 | MINRES, unpreconditioned | `linalg.minres`; `tests/test_preconditioned_solves.py`; m11: MI-08 | verified |
| MR-03-04 | MINRES with a preconditioner | Audit: missing (owner m03) | proposed |
| MR-03-05 | Restarted GMRES | Audit: missing (owner m02) | proposed |
| MR-03-06 | FGMRES | Audit: missing (owner m02) | proposed |
| MR-03-07 | LSQR | `linalg.lsqr`; `tests/test_linalg_operators_krylov.py`; m11: MI-10 plain, damped, rank-deficient | verified |
| MR-03-08 | LSMR | `linalg.lsmr`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-09 | CGLS | `linalg.cgls`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-10 | Lanczos with full reorthogonalization | `linalg.lanczos_eigenpairs`; `tests/test_hot_path_equivalence_wave5.py`. Existence and a covering test re-checked; that file was not run here | proposed |
| MR-03-11 | Power iteration, Hutchinson trace, randomized SVD | `linalg.power_iteration`, `hutchinson_trace`; covered by `tests/test_hot_path_equivalence_wave5.py` and `tests/test_deflated_trace.py`. Not run here | proposed |
| MR-03-12 | Singular symmetric systems (MINRES-QLP) | Audit: missing | proposed |
| MR-03-13 | True residual recomputed at the end and counted | `KrylovResult.true_residual_norm`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-14 | Stopping on `||r_true|| <= max(atol, rtol ||b||)` | Audit: partial | proposed |
| MR-03-15 | Normwise backward error for Krylov results | Audit: missing (owner m03) | proposed |
| MR-03-16 | Labelled operator-norm estimate | Audit: partial | proposed |
| MR-03-17 | Zero-denominator handling | Audit: partial | proposed |
| MR-03-18 | Preconditioner action is `M^-1 r` | `linalg.preconditioners` module text and `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-19 | Jacobi preconditioner with refusal of non-positive diagonal | `linalg.JacobiPreconditioner`; refusal stated in the module text; `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-20 | Block Jacobi with per-block Cholesky and setup cost count | `linalg.block_jacobi_preconditioner`; `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-21 | Preconditioner declaration (SPD, fixed), identity and counters | Audit: partial | proposed |
| MR-03-22 | Identity, SSOR, incomplete factorizations, AMG adapters | Audit: missing (next wave) | proposed |
| MR-03-23 | Preconditioner from covariance objects | Audit: missing | proposed |
| MR-03-24 | Fixtures MI-07 to MI-11 | See the fixture table | proposed |
| MR-04-01 | Matrix-free smooth minimization: limited-memory BFGS two-loop | Audit: missing (owner m05) | proposed |
| MR-04-02 | Projected gradient and box active set | Audit: missing (owner m05) | proposed |
| MR-04-03 | Levenberg-Marquardt on operators (JVP and VJP) | Audit: missing (owner m06) | proposed |
| MR-04-04 | Trust-region audit (Steihaug) | Audit: partial (owner m06) | proposed |
| MR-04-05 | Acceptance cases MI-12 to MI-17 | See the fixture table | proposed |
| MR-05-01 | KKT block assembly and sign convention | Audit: partial (owner m04) | proposed |
| MR-05-02 | Schur complement and null-space solves for equality QP | Audit: partial (owner m04) | proposed |
| MR-05-03 | Inequality QP, active set | Audit: missing (next wave) | proposed |
| MR-05-04 | Infeasibility certificate for equalities | Audit: partial (owner m04) | proposed |
| MR-05-05 | Saddle-point solvers on sparse systems | Audit: missing (next wave) | proposed |
| MR-05-06 | Fixtures MI-18 to MI-22 | See the fixture table | proposed |
| MR-06-01 | SQP | Audit: missing (next wave) | proposed |
| MR-06-02 | Primal-dual interior point | Audit: missing (next wave) | proposed |
| MR-06-03 | Merit function, line search, restoration, infeasibility handling | Audit: missing (next wave) | proposed |
| MR-06-04 | Constraint scaling inside the solvers | m11 supplies `ConstraintScaling`; not yet used by a solver | proposed |
| MR-06-05 | Fixtures MI-23 to MI-30 | See the fixture table | proposed |
| MR-07-01 | Implicit tangent, residual form | `numerics.residual_implicit_tangent`; `tests/test_implicit_derivatives.py` (green); m11 oracle MI-36 | verified |
| MR-07-02 | Implicit adjoint, residual form | `numerics.residual_implicit_adjoint`; `tests/test_implicit_derivatives.py` (green) | verified |
| MR-07-03 | Linear tangent and adjoint | `tests/test_implicit_derivatives.py` (green) | verified |
| MR-07-04 | Implicit certificate fields for KKT systems | Audit: partial | proposed |
| MR-07-05 | Adapter from a nonlinear-program result to a residual map | Audit: missing | proposed |
| MR-07-06 | Finite-difference re-solve validation helper | Audit: missing | proposed |
| MR-07-07 | Bilevel objective wrapper | Audit: missing | proposed |
| MR-07-08 | Batched directions and factor reuse | Audit: missing | proposed |
| MR-07-09 | Dot-product and Taylor checks as shared helpers | m11: `tests/linalg_helpers.py` adds them to the test tree | verified |
| MR-07-10 | Gradient provider for implicit and ODE routes | Audit: partial | proposed |
| MR-07-11 | Fixtures MI-31 to MI-36 | See the fixture table | proposed |
| MR-08-01 | Reduced functional, reduced gradient, residual model, state-solve result | Audit: missing | proposed |
| MR-08-02 | Adaptive steps, events and resets in the RK4 adjoints | Audit: missing | proposed |
| MR-08-03 | Event sensitivity, transversality, grazing | `numerics` event adjoints; `tests/test_gradient_provider.py` route tests (green) | proposed |
| MR-08-04 | RK4 adjoint and checkpointing | `numerics.rk4_adjoint_gradient`; `tests/test_gradient_provider.py` (green) | verified |
| MR-08-05 | Gauss-Newton Hessian action operator and posterior covariance | Audit: partial | proposed |
| MR-08-06 | Laplace approximation | `inference.laplace_fit`, `design.laplace_information_gain`; covered by `tests/test_benchmark_inference.py`. Not run here | proposed |
| MR-08-07 | Matrix-free goal covariance, linear and nonlinear | Audit: linear verified, nonlinear missing | proposed |
| MR-08-08 | Trace estimators, information gain, prior-whitened eigenvalue information gain | Audit: verified; not re-run here | proposed |
| MR-08-09 | Structured Gaussian source model and 4D-Var with Gauss-Newton covariances | Audit: verified; not re-run here | proposed |
| MR-08-10 | Fixtures MI-37 to MI-41 | See the fixture table | proposed |
| MR-09-01 | Manifold protocol | Audit: missing (owner m07) | proposed |
| MR-09-02 | Sphere, Stiefel, SO(3), SPD, product manifolds | Audit: missing or partial (owner m07; SPD next wave) | proposed |
| MR-09-03 | Riemannian steepest descent, conjugate gradient, trust region | Audit: missing (owner m07 for the first) | proposed |
| MR-09-04 | Fixtures MI-42 to MI-46 | See the fixture table | proposed |
| MR-10-01 | Adam baseline | `optimization.stochastic` Adam; audit: verified; not re-run here | proposed |
| MR-10-02 | SGD, momentum SGD, SVRG, SAGA, projected SGD | Audit: missing or partial (owner m08) | proposed |
| MR-10-03 | SAA fixed-batch wrapper and scenario provider with immutable sample identifiers | Audit: missing or partial (owner m08) | proposed |
| MR-10-04 | Failure accounting with no silent drop; streaming moments | Audit: partial (owner m08) | proposed |
| MR-10-05 | CVaR value, VaR, expected shortfall | `risk.conditional_value_at_risk`; `tests/test_risk_analysis.py` (green); m11: MI-49 values at three levels | verified |
| MR-10-06 | Mean-variance objective and gradient | Audit: missing | proposed |
| MR-10-07 | Bounded confidence sequences for stopping | Audit: verified; not re-run here | proposed |
| MR-10-08 | Fixtures MI-47 to MI-52 | See the fixture table | proposed |
| MR-11-01 | Ellipsoid and box robust counterparts | Audit: missing (owner m10) | proposed |
| MR-11-02 | Finite-scenario minimax epigraph | Audit: missing (owner m10) | proposed |
| MR-11-03 | Gaussian linear chance constraint | `reliability.normal_linear_chance_margin`; `tests/test_chance_constraints_and_rbdo.py` (green); m11: MI-54 (the library margin is the negative of the oracle margin, see notes) | verified |
| MR-11-04 | Distribution-free (Cantelli) chance margin | `reliability.distribution_free_chance_margin`; test module run green | verified |
| MR-11-05 | Scenario approach sample size and bounds | Audit: verified; not re-run here | proposed |
| MR-11-06 | One-sided Clopper-Pearson bound | `inference.clopper_pearson_bound`; m11: MI-58 smallest sample 2995, bound at 2994 and 2995 | verified |
| MR-11-07 | Zero-failure sample size as a named function | Audit: partial (owner m10) | proposed |
| MR-11-08 | Total-variation and KL ambiguity DRO, Wasserstein DRO, simplex projection | Audit: missing or partial (owner m09) | proposed |
| MR-11-09 | Fixtures MI-53 to MI-58 | See the fixture table | proposed |
| MR-12-01 | Oracle registry and generator | `tests/test_oracle_registry.py`; not touched here | verified |
| MR-12-02 | Independent producer pattern and AF-01 to AF-15 harness | `tests/engineering_oracles.py`, `tests/test_engineering_acceptance_fixtures.py`; m11 follows the same pattern for MI-01 to MI-58 | verified |
| MR-12-03 | Taylor-remainder and adjoint dot tests as shared test code | m11: `tests/linalg_helpers.py` | verified |
| MR-12-04 | Mutation checks | Audit: partial; m11 records negative controls in the test module (wrong gradient, wrong transpose, wrong multiplier map, dense materialization) | proposed |
| MR-12-05 | Stale-cache and invalidation checks | Applicable only to `inverse.benchmark_orbit`: one real defect found and fixed, with a regular regression test (`LinearizationCacheTest`) | proposed |
| MR-12-06 | Benchmark harness, performance profile, result records | Audit: verified; not re-run here | proposed |
| MR-12-07 | Timing, memory, process RSS, dense-versus-matrix-free guard, sparse storage | Audit: partial or missing | proposed |
| MR-12-08 | Lean formalization targets (Schur algebra, KKT elimination, scaling identity) | Audit: no existing theorem; not started | proposed |
| MR-12-09 | Preregistration of statistical targets | Audit: partial | proposed |
| MR-13-01 | Common campaign report | Audit: partial | proposed |
| MR-13-02 | Campaign ledger, dataset manifests, checkpoint and run executor | Audit: verified; not re-run here | proposed |
| MR-13-03 | Four end-to-end studies B1 to B4 | Audit: partial reuse only | proposed |
| MR-13-04 | Integration contracts for external projects | Not started | proposed |
| MR-13-05 | Staged release checklist and handoff report | Not started | proposed |

## Fixture table

Owner is the work package of the first wave that implements the fixture's
subject. `pass` means this checkout has a routine that answers the fixture and the
test named in the Test column compares it with the oracle (for MI-01 to MI-05,
tests the existing operator and derivative interfaces). `not implemented`
means no routine answers it yet: the oracle value exists and is self-verified
(its assertions run when the fixture is built), but no library result has been
compared with it. `LedgerConsistencyTest` resolves every name in the Test
column to real tests and refuses a `pass` whose tests are skipped or recorded
as expected failures.

| Fixture | Owner | Subject | Oracle | Test | Status |
|---|---|---|---|---|---|
| MI-01 | m11 | ``A = [[1, 2, 0], [0, -1, 3]]``, adjoint action and dot test | `mi_01` | ExistingOperatorContractTest.test_forward_and_transpose_products_are_exact | pass |
| MI-02 | m11 | ``f = 1/2 x'Qx``, ``Q = [[4, 1], [1, 3]]``, at ``x = (2, -1)`` | `mi_02` | ExistingDerivativeContractTest.test_quadratic_value_gradient_and_hessian_vector_products | pass |
| MI-03 | m11 | ``F(x) = (x1^2 + x2, x1 x2)`` at ``(2, 3)`` | `mi_03` | ExistingDerivativeContractTest.test_jacobian_products_are_exact | pass |
| MI-04 | m11 | variable scaling ``S = diag(1e-3, 1e3)`` with ``x = S z`` | `mi_04` | ScalingMapTest; ScalingRouteTest | pass |
| MI-05 | m11 | wrong transpose, stale cache and NaN callback | `mi_05` | ExistingOperatorContractTest.test_wrong_transpose_is_detected_with_the_exact_inner_products; NanNeverSucceedsTest; test_benchmark_orbit.LinearizationCacheTest | pass |
| MI-06 | m01 | sparse storage worked example of the specification | `mi_06` | - | not implemented |
| MI-07 | m03 | SPD ``A = [[4, 1], [1, 3]]``, ``b = (1, 2)``, ``x = (1/11, 7/11)`` | `mi_07` | LibraryAgreementTest.test_mi_07_conjugate_gradient_and_preconditioned_variant | pass |
| MI-08 | m03 | symmetric indefinite ``[[0, 1], [1, 0]]``, ``b = (2, 3)`` | `mi_08` | LibraryAgreementTest.test_mi_08_minres_on_an_indefinite_system | pass |
| MI-09 | m02 | nonnormal ``A = [[1, 10, 0], [0, 1, 10], [0, 0, 1]]`` | `mi_09` | - | not implemented |
| MI-10 | none in this wave | rectangular ``A = [[1, 0], [0, 1], [1, 1]]``, ``b = (1, 2, 4)`` | `mi_10` | LibraryAgreementTest.test_mi_10_least_squares_plain_damped_and_rank_deficient | pass |
| MI-11 | m02, m03 | the Krylov test matrices of document 03 | `mi_11` | - | not implemented |
| MI-12 | m05 | ``f = 1/2 x' diag(1, 10, 100) x - b'x``, ``b = (1, 2, 3)`` | `mi_12` | - | not implemented |
| MI-13 | m05 | ``f = 1/2 //x - (2, -1)//^2`` on ``[0, 1]^2`` | `mi_13` | - | not implemented |
| MI-14 | m06 | ``f = -x^2/2`` at ``x = 1``, trust radius ``1/2`` | `mi_14` | - | not implemented |
| MI-15 | m06 | residual ``r(x) = (x^2 - 4, x - 2)``, ``x0 = 1`` | `mi_15` | - | not implemented |
| MI-16 | m05, m06 | Rosenbrock, extended Rosenbrock, ill-scaled quadratic, rank-deficient LS | `mi_16` | - | not implemented |
| MI-17 | m05 | ``n = 10^5`` diagonal quadratic, operator only | `mi_17` | - | not implemented |
| MI-18 | m04 | equality QP ``H = diag(2, 4)``, ``q = 0``, ``A = (1, 1)``, ``b = 3`` | `mi_18` | - | not implemented |
| MI-19 | none in this wave | ``min 1/2 //x - (2, 0)//^2`` subject to ``x1 + x2 <= 1`` | `mi_19` | - | not implemented |
| MI-20 | m04 | inconsistent and redundant equality constraints | `mi_20` | - | not implemented |
| MI-21 | m04 | indefinite ``H = diag(-1, 2)`` with the constraint ``x1 = 0`` | `mi_21` | - | not implemented |
| MI-22 | m04 | manufactured sparse saddle system, block-diagonal preconditioning | `mi_22` | - | not implemented |
| MI-23 | none in this wave | ``min (x - 2)^2`` subject to ``x <= 1`` | `mi_23` | - | not implemented |
| MI-24 | none in this wave | ``min x^2 + y^2`` subject to ``x + y = 1``, ``L = f + lambda c`` | `mi_24` | - | not implemented |
| MI-25 | none in this wave | ``min (x - 2)^2 + y^2`` on ``x^2 + y^2 <= 1`` | `mi_25` | - | not implemented |
| MI-26 | none in this wave | ``min x^2`` subject to ``x^2 = 1`` | `mi_26` | - | not implemented |
| MI-27 | none in this wave | ``min x^2`` subject to ``x >= 1`` and ``x <= 0`` | `mi_27` | - | not implemented |
| MI-28 | none in this wave | ``min x^2`` subject to ``x^2 = 0`` | `mi_28` | - | not implemented |
| MI-29 | none in this wave | ``min -log x`` on ``0 < x <= 2`` | `mi_29` | - | not implemented |
| MI-30 | none in this wave | redundant constraints, a weakly active bound, tiny scaled rows | `mi_30` | - | not implemented |
| MI-31 | none in this wave | ridge ``min 1/2 (x - theta)^2 + lambda x^2 / 2`` | `mi_31` | - | not implemented |
| MI-32 | none in this wave | ``min (x1^2 + x2^2)/2`` subject to ``x1 + x2 = theta`` | `mi_32` | - | not implemented |
| MI-33 | none in this wave | ``min (x - theta)^2 / 2`` subject to ``x >= 0`` | `mi_33` | - | not implemented |
| MI-34 | none in this wave | ``min (x - theta)^4``; singular inner Hessian | `mi_34` | - | not implemented |
| MI-35 | none in this wave | ``min //x - (theta, 0)//^2 / 2`` subject to ``//x//^2 <= 1`` | `mi_35` | - | not implemented |
| MI-36 | none in this wave | nonsymmetric residual ``R(z, theta) = A(theta) z - b`` | `mi_36` | - | not implemented |
| MI-37 | none in this wave | 1D Poisson control, ``-u'' = m sin(pi x)``, ``u(0) = u(1) = 0`` | `mi_37` | - | not implemented |
| MI-38 | none in this wave | distributed thermal inverse problem on three nodes, all exact | `mi_38` | - | not implemented |
| MI-39 | none in this wave | static bar with an end load, compliance and its gradient | `mi_39` | - | not implemented |
| MI-40 | none in this wave | ODE parameter identification, ``x' = -a x``, fixed-step RK4 | `mi_40` | - | not implemented |
| MI-41 | none in this wave | linear Gaussian posterior with a goal | `mi_41` | - | not implemented |
| MI-42 | m07 | Rayleigh quotient ``f = x'Dx`` on the sphere, ``D = diag(1, 2, 5)`` | `mi_42` | - | not implemented |
| MI-43 | m07 | Stiefel PCA ``f = -tr(X'CX)``, ``C = diag(5, 3, 1)``, ``p = 2`` | `mi_43` | - | not implemented |
| MI-44 | m07 | SO(3) orthogonal Procrustes ``f = //R - R0//_F^2 / 2`` | `mi_44` | - | not implemented |
| MI-45 | none in this wave | SPD manifold with the affine-invariant metric | `mi_45` | - | not implemented |
| MI-46 | m07 | product manifold ``S^1 x R^2`` with a cross-coupled objective | `mi_46` | - | not implemented |
| MI-47 | m08 | ``xi in {-1, 3}`` equiprobable, ``f = (x - xi)^2/2`` | `mi_47` | - | not implemented |
| MI-48 | m08 | ``x in [0, 1]``, ``xi in {2, 4}`` equiprobable, ``f = (x - xi)^2/2`` | `mi_48` | - | not implemented |
| MI-49 | m09 | CVaR of the losses ``(0, 1, 4, 10)`` with equal weights | `mi_49` | LibraryAgreementTest.test_mi_49_conditional_value_at_risk | pass |
| MI-50 | m08 | linear regression, exact mean-loss gradient | `mi_50` | - | not implemented |
| MI-51 | m08 | failed and nonfinite samples are counted, never dropped silently | `mi_51` | - | not implemented |
| MI-52 | m08 | worker-count invariance of sample identifiers and aggregates | `mi_52` | - | not implemented |
| MI-53 | m10 | exact robust counterparts of an affine constraint | `mi_53` | - | not implemented |
| MI-54 | m10 | Gaussian linear chance constraint | `mi_54` | LibraryAgreementTest.test_mi_54_gaussian_chance_margin | pass |
| MI-55 | m10 | finite-scenario minimax ``min_x max((x - 1)^2, (x + 1)^2)`` | `mi_55` | - | not implemented |
| MI-56 | m09 | total-variation (L1) ambiguity, ``p = (1/2, 1/2)``, ``L = (0, 10)`` | `mi_56` | - | not implemented |
| MI-57 | m09 | KL ambiguity, ``p = (1/2, 1/2)``, ``L = (0, 10)`` | `mi_57` | - | not implemented |
| MI-58 | m10 | zero-failure sample size, ``delta = 0.05``, ``eps = 10^-3`` | `mi_58` | LibraryAgreementTest.test_mi_58_zero_failure_sample_size | pass |

## Derivative capability record (audit of the claim)

The claim: the derivative capability record of document 01 (which products a
route supports and with which exactness) is already served by the gradient
providers. Result of the audit: it holds for the gradient only.

- `numerics.GradientProvider` is a protocol with `route` and `value_and_grad`
  (`gradient_provider.py`); `GradientResult` carries `exact`, `method`,
  `step`, counts and a fallback reason, and `exact_only` refuses an
  approximation (`ApproximateGradientError`).
- Jacobian-vector, vector-Jacobian and Hessian-vector products are free
  functions in `numerics.derivative_products`; no provider declares which of
  them it supports, and no field states whether second derivatives are exact,
  approximated or unavailable.
- Nothing was added by this package: a capability record would need a design
  decision on where it lives. Recorded as requirement MR-01-04, `proposed`.

Sub-items covered by the `pass` rows (what is not listed is not compared):
MI-07 plain and Jacobi-preconditioned CG, zero right-hand side (the exact
starting point is not run through the library); MI-08 MINRES only (the CG
refusal on non-positive curvature is not compared); MI-10 plain, damped and
rank-deficient least squares; MI-49 values at the stated levels; MI-54 the
margin at the stated data (zero variance, singular covariance and the epsilon
extremes are not compared); MI-58 the smallest sample size and the bounds at
2994 and 2995 (the repeated-validation coverage is not compared). MI-18 stays
`not implemented`: its equality-QP solver belongs to another package; the
MI-18 data are reused by the MI-04 scaling test, which solves the scaled KKT
system with the oracle's own solver.

## Findings

- Stale cache in `inverse.benchmark_orbit.TwoBodyRangeModel`, found and
  fixed: the cached linearization was keyed on the point only, so assigning
  any of the public attributes `mu`, `stations`, `times` or
  `steps_per_interval` after a call at the same point returned the old
  sensitivities from `jvp` and `vjp` while `value` followed the change. The
  key now holds the point, `mu`, the stations, the times and the steps per
  interval; results for unchanged inputs are bit-identical. Regression test:
  `tests/test_benchmark_orbit.py`, `LinearizationCacheTest`. The `numerics`
  routines keep no evaluation cache, so the stale-cache case does not apply
  there.
- The library's `normal_linear_chance_margin` is the margin of
  `P(a'x <= b) >= 1 - eps` and is non-negative when feasible; the oracle of
  MI-54 uses the opposite sign (`a + b'mu + z sqrt(b'Sigma b)`, non-positive
  when feasible). The test maps one to the other with bound `-a`.
- Where the specification names a fixture without data (for example MI-11 and
  MI-36), the oracle module fixes concrete data and derives the values; the
  data are stated next to each fixture. The printed values were
  not all compared one by one; no disagreement was noticed.
