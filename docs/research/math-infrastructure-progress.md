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
| MR-01-08 | Solve result with status, counts, residuals, stop reason | `KrylovResult` has `status` and `stopped_by_callback` since ADR-0385, and `GMRESResult` adds cycle, step and product counts (ADR-0384); no factor count and no scaled residual are reported | partial |
| MR-01-09 | Common status vocabulary | Audit: not shared, no enumeration | proposed |
| MR-01-10 | Variable scaling and multiplier conversion (`x = S z`, `g_z`, `H_z`, `J_z`, constraint scaling) | m11: `numerics.VariableScaling`, `ConstraintScaling` (experimental, ADR-0393). Tests that call the module: exact values of MI-04 (`ScalingMapTest`), bit-for-bit Hessian symmetry, overflow-order cases, the callback forms, the Jacobian and VJP checks against forward and reverse mode, and an exact scaled KKT solve whose data come from MI-18. The Taylor-scan, forward-mode gradient and reverse-over-forward tests check the oracle values `gradient_z` and `hessian_z` against AD, not the module | verified |
| MR-01-11 | Optional-backend lazy import and dtype rule | Audit: NumPy backend lazy; no float64 declaration for the Krylov layer | proposed |
| MR-01-12 | Stability registry for new APIs | Every module of the first wave is registered `experimental` in `foundations.stability` (`linalg.sparse`, `linalg.gmres`, `linalg.kkt`, `optimization.qp`, `optimization.lbfgs`, `optimization.box_active_set`, `optimization.operator_least_squares`, `optimization.manifolds`, `optimization.riemannian`, `optimization.sgd`, `optimization.saa`, `risk.optimization`, `risk.dro`, `reliability.robust`, `numerics.variable_scaling`), and so is every new module of the second wave (`optimization.qp_active_set`, `optimization.nlp`, `optimization.interior_point`, `numerics.solution_derivatives`, `inverse.reduced_functional`, `inverse.goal_posterior`, `optimization.manifold_spd`, `optimization.riemannian_trust_region`, `linalg.incomplete_factorization`, `linalg.sparse_factorization`); `linalg.krylov` still inherits package-level stable | partial |
| MR-01-13 | Test helper: adjoint dot-product probe | m11: `tests/linalg_helpers.py` `adjoint_probe`, with a wrong-transpose negative control | verified |
| MR-01-14 | Test helper: Taylor remainder scan, first and second order, HVP gradient remainder | m11: `tests/linalg_helpers.py` `taylor_scan`, `hessian_vector_scan`; slopes 1, 2, 3 on a non-polynomial function, exact-zero detection, wrong-gradient control. `inverse.check_derivatives` also exists | verified |
| MR-01-15 | Test helper: operator-call counters | `linalg.CountingOperator`; m11 `counted`, `assert_call_budget` | verified |
| MR-01-16 | Test helper: forbidden dense materialization | m11: `tests/linalg_helpers.py` `no_dense_guard` (patches the name `materialize` in `probstat` modules, restores it also in modules first imported inside the block); matrix-free LSQR runs under it. Scope: only calls of `materialize` are seen; a dense matrix built through `matvec` or `to_dense` is not, and an aliased import is not patched | partial |
| MR-01-17 | Test helper: seeded exact fixture generator independent of the library | m11: `tests/math_infra_oracles.py` (standard library only; syntax-tree check and clean-interpreter test), `seeded_integer_matrix`, `seeded_integer_vector` | verified |
| MR-01-18 | NaN and wrong-length callback output rejected | `tests/test_linalg_operators_krylov.py`; m11: `NanNeverSucceedsTest` (CG, MINRES, LSQR and `adjoint_test` never report success on a NaN or infinite callback; all raised `ValueError` when run). NaN-returning objectives in the derivative routes are not refused (not covered) | verified |
| MR-01-19 | Fixtures MI-01 to MI-05 | See the fixture table | verified |
| MR-02-01 | COO builder with index validation, duplicate summation, explicit zeros | `linalg.COOBuilder`, `from_triplets`: validation at insertion, stable counting sort, duplicates summed in input order, explicit-zero policy, nonfinite refusal; `test_linalg_sparse.Mi06FixtureTests`. Index width: Python integers, memory only (module docstring) | verified |
| MR-02-02 | CSR immutable storage | `linalg.CSRMatrix`: immutable, invariants checked, the first violated invariant named; `Mi06FixtureTests.test_mi_06_malformed_arrays_are_refused`, `ImmutabilityAndConversionTests` | verified |
| MR-02-03 | CSC storage and O(nnz) transpose | `linalg.CSCMatrix`; transpose by counting in `O(nnz + m + n)` (`Mi06FixtureTests.test_mi_06_transpose_twice_is_the_identity`). The complexity is by construction (EQ-LINALG-SPARSE-002); no timing fit was made | verified |
| MR-02-04 | Sparse matvec and transpose action without dense fallback | `matvec` and `rmatvec` of both formats, accepted by `conjugate_gradient`, `minres`, `lsqr` and `lsmr`, with `materialize` patched to fail (`OperatorProtocolTests`, `test_solvers_never_materialize_a_sparse_matrix`) | verified |
| MR-02-05 | Sparse diagonal, symmetry report, submatrix, block assembly, diagonal shift | `diagonal`, row and column norms, `scale`, `shift_diagonal`, `symmetry_report`, `submatrix` (`OperationTests`). Block assembly goes through the existing stack operators: `VStackOperator` and `BlockDiagonalOperator` are tested with CSR input, `HStackOperator` and `ComposedOperator` are not tested with sparse input | partial |
| MR-02-06 | Sparse factorization with solve, transposed solve | `linalg.sparse_cholesky` (symmetric positive definite, with `solve` and `solve_many`, an ordering, fill and flop counts, refusal of a pivot that is not positive) and `linalg.sparse_factorization.sparse_ldl_quasidefinite` (quasi-definite, inertia) (ADR-0427); `test_sparse_factorization.ExactCholeskyTests`, `SymbolicTests`, `RefusalTests`, `QuasiDefiniteTests`. Not covered: nonsymmetric LU and a transposed solve (for a symmetric matrix the transposed solve is the solve), numerical pivoting for general indefinite matrices | partial |
| MR-02-07 | Optional SciPy interoperability | Not implemented: no SciPy code path exists in `linalg.sparse` | deferred |
| MR-02-08 | Symbolic versus numeric factor reuse | `linalg.symbolic_cholesky` returns a `SymbolicFactorization` (the pattern is computed before any value) and `sparse_cholesky(matrix, symbolic=...)` reuses it and refuses a different pattern (`test_sparse_factorization.SymbolicTests.test_symbolic_reuse_for_new_values_and_refusal_for_new_pattern`); symmetric factorizations only, and no backend library, so no statement about SciPy | verified |
| MR-02-09 | Matrix-free kept distinct from sparse; dense conversion only with an explicit limit | Sparse matrices keep entries you can read and are separate from matrix-free operators; `to_dense` needs an explicit `max_entries` (`test_to_dense_needs_an_explicit_limit`) | verified |
| MR-02-10 | Fixture MI-06 | `MI-06` passes; see the fixture table | verified |
| MR-02-11 | 1D Poisson tridiagonal, eigenvalues `2 - 2 cos(j pi/(n+1))` | `linalg.sparse_poisson_1d`: `nnz = 3n - 2`, eigenpairs `2 - 2 cos(j pi/(n+1))`, n = 10, 1000 and 100000 (`PoissonFixtureTests`; the matrix-free oracle is a stencil written in the test) | verified |
| MR-02-12 | 2D five-point Laplacian by Kronecker sum | `linalg.sparse_poisson_2d` by Kronecker sum: stencil equality on four grids and `nnz` at 32^2, 128^2 and 256^2; sine modes are checked at 32^2 only | partial |
| MR-02-13 | 1D bar stiffness assembly and free-free null space | `linalg.assemble_bar_stiffness`: first node eliminated, element order and node numbering do not matter, a free-free bar reports its rigid modes and is not shifted (`BarStiffnessTests`) | verified |
| MR-02-14 | Nonsymmetric sparse factorization residual for A and A' | Not implemented: the sparse factorizations of ADR-0427 are symmetric only | deferred |
| MR-02-15 | Memory and performance gates at n = 10^4 and 10^5 | Structural size and traced allocation are measured at n = 10^4 (`test_traced_peak_memory_at_ten_thousand`, `test_no_dense_guard_at_ten_thousand`); the n = 10^5 cases run in the slow tier only. The sparse Cholesky of the 100 x 100 grid (`n = 10^4`) runs under the dense-materialization guard with `to_dense` patched to fail, `nnz(L)` is bounded by `25 n` for minimum degree, and fill and flops of three orderings are reported (ADR-0427). No RSS, no stored timing logs and no comparison with SciPy or a matrix-free operator; no timing claim is made beyond the measurements recorded in ADR-0427 | partial |
| MR-03-01 | Preconditioned CG (SPD) | `linalg.conjugate_gradient(preconditioner=...)`; `tests/test_preconditioned_solves.py` (43 tests, green); m11: MI-07 against exact fractions | verified |
| MR-03-02 | CG breakdown on an indefinite operator (`p'Ap <= 0`) | `conjugate_gradient` stops with `breakdown` when `p'Ap <= 0` and with `preconditioner_breakdown` when `r'Pr <= 0`; audit only, no source change (ADR-0385). The test is exactly `<= 0`, so a tiny positive curvature from rounding is accepted. `test_linalg_minres_preconditioned.ConjugateGradientAuditTests` | verified |
| MR-03-03 | MINRES, unpreconditioned | `linalg.minres`; `tests/test_preconditioned_solves.py`; m11: MI-08 | verified |
| MR-03-04 | MINRES with a preconditioner | `linalg.minres(..., preconditioner=P)` in the `P`-inner product; success only on the true Euclidean residual (ADR-0385). `test_linalg_minres_preconditioned.PreconditionedMinresTests`; the unpreconditioned path is bit-identical to a frozen copy of the base (`UnpreconditionedBitIdentityTests`) | verified |
| MR-03-05 | Restarted GMRES | `linalg.gmres` (ADR-0384): Arnoldi with modified Gram-Schmidt, Givens rotations, right preconditioning, true residual recomputed at every restart; `test_linalg_gmres` (exact rational routes and counting tests) | verified |
| MR-03-06 | FGMRES | `linalg.gmres(..., flexible=True)`: a varying preconditioner converges, the ordinary form does not, and flexible equals ordinary for a fixed `P` (`test_linalg_gmres.FlexibleTests`) | verified |
| MR-03-07 | LSQR | `linalg.lsqr`; `tests/test_linalg_operators_krylov.py`; m11: MI-10 plain, damped, rank-deficient | verified |
| MR-03-08 | LSMR | `linalg.lsmr`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-09 | CGLS | `linalg.cgls`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-10 | Lanczos with full reorthogonalization | `linalg.lanczos_eigenpairs`; `tests/test_hot_path_equivalence_wave5.py`. Existence and a covering test re-checked; that file was not run here | proposed |
| MR-03-11 | Power iteration, Hutchinson trace, randomized SVD | `linalg.power_iteration`, `hutchinson_trace`; covered by `tests/test_hot_path_equivalence_wave5.py` and `tests/test_deflated_trace.py`. Not run here | proposed |
| MR-03-12 | Singular symmetric systems (MINRES-QLP) | Not implemented (ADR-0385 names MINRES-QLP as a later item) | deferred |
| MR-03-13 | True residual recomputed at the end and counted | `KrylovResult.true_residual_norm`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-14 | Stopping on ` | `gmres` and the preconditioned `minres` declare success only on the recomputed true residual (`test_linalg_gmres.CountingTests`, `PreconditionedMinresTests.test_converged_implies_true_euclidean_residual`); the other Krylov routines were not changed here and not re-audited | partial |
| MR-03-15 | Normwise backward error for Krylov results | `linalg.normwise_backward_error` with `BackwardErrorEstimate` (`BackwardErrorTests`); a function only, the solvers do not report it | partial |
| MR-03-16 | Labelled operator-norm estimate | `BackwardErrorEstimate.operator_norm_source` labels the norm `given` or estimated (`BackwardErrorTests.test_estimated_norm_is_labelled_and_leans_high`) | verified |
| MR-03-17 | Zero-denominator handling | A zero denominator with a nonzero residual gives `inf`, not zero (`BackwardErrorTests.test_zero_denominator_with_nonzero_residual_is_not_zero`); `gmres` handles `b = 0` as `zero_rhs`; the older solvers were not re-audited | partial |
| MR-03-18 | Preconditioner action is `M^-1 r` | `linalg.preconditioners` module text and `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-19 | Jacobi preconditioner with refusal of non-positive diagonal | `linalg.JacobiPreconditioner`; refusal stated in the module text; `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-20 | Block Jacobi with per-block Cholesky and setup cost count | `linalg.block_jacobi_preconditioner`; `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-21 | Preconditioner declaration (SPD, fixed), identity and counters | `linalg.incomplete_factorization`: `declared_property` (`"spd"` or `"general"`), `applications`, `transpose_applications` and `setup_cost` on ILU(0), IC(0) and SSOR (`test_incomplete_factorization.Ilu0Tests.test_declared_general_and_counted`, `SolverIntegrationTests`, `DeclaredPropertyTests`). Jacobi, block Jacobi and the identity are known SPD through `declared_property` but carry no counters of their own | partial |
| MR-03-22 | Identity, SSOR, incomplete factorizations, AMG adapters | SSOR, ILU(0) and IC(0) are implemented and tested against exact rational constructions (ADR-0426); the identity is `IdentityOperator`. Algebraic multigrid adapters are not implemented | partial |
| MR-03-23 | Preconditioner from covariance objects | Audit: missing | proposed |
| MR-03-24 | Fixtures MI-07 to MI-11 | All five pass (MI-11 since ADR-0426); see the fixture table | verified |
| MR-03-25 | ILU(0): defining property, exact LU on a tridiagonal matrix, transpose solve, refusals | `linalg.ilu0`; `test_incomplete_factorization.Ilu0Tests`, `TransposeContractTests` | verified |
| MR-03-26 | IC(0): exact Cholesky on a tridiagonal matrix, reported shift policy, refusal with `shift="none"` | `linalg.ic0`; `test_incomplete_factorization.Ic0Tests` (Kershaw-type matrix: pivot -5 against the exact pivots 3, 5/3, 3/5, 1/3) | verified |
| MR-03-27 | SSOR with `0 < w < 2`, transpose solve, declared property | `linalg.ssor`; `test_incomplete_factorization.SsorTests` (dense `M` in `Fraction`) | verified |
| MR-03-28 | CG and MINRES refuse a preconditioner that is not declared SPD | `linalg.preconditioned_cg`, `preconditioned_minres`; `test_incomplete_factorization.SolverIntegrationTests.test_cg_and_minres_refuse_a_general_preconditioner` | verified |
| MR-03-29 | Measured study of GMRES, CG and MINRES over preconditioners | `linalg.preconditioner_study`; `test_incomplete_factorization.StudyTests`, `StudyShiftTests` (operation counts, residuals recomputed from `A`, the IC(0) shift column; one pair of 12 x 12 matrices; no claim of general speedup) | partial |
| MR-04-01 | Matrix-free smooth minimization: limited-memory BFGS two-loop | `optimization.minimize_lbfgs`, `two_loop_direction` (ADR-0387): memory cap, curvature skip or damping, strong-Wolfe search of `minimize_bfgs`, evaluation budget; `test_lbfgs_box.TwoLoopTests`, `CurvatureSafeguardTests`, `SafeguardEndToEndTests` | verified |
| MR-04-02 | Projected gradient and box active set | `optimization.minimize_box_projected`, `projected_gradient_residual`, `box_kkt_report` (ADR-0387): active/free partition, projected Cauchy step, KKT signs and signed multipliers; labelled not L-BFGS-B; `BoxSolverTests`, `ProjectedResidualTests` | verified |
| MR-04-03 | Levenberg-Marquardt on operators (JVP and VJP) | `optimization.operator_least_squares`, `derivative_product_callbacks`, `jacobian_operator` (ADR-0388): damped steps by LSQR or LSMR on `J D^-1`, gain-ratio updates, attempt history, separate counts; `test_operator_least_squares` (the dense `least_squares` stays the reference). Not done: bounds, robust losses, a preconditioner for the inner solve | verified |
| MR-04-04 | Trust-region audit (Steihaug) | Audit of `trust_region_newton_cg` and `steihaug_cg` against MI-14 (ADR-0388): the fixture holds with no source change; one defect found in `trust_region._boundary_tau` (overflow) and fixed, see the findings table. `test_operator_least_squares.TestMI14TrustRegionAudit`, `TestTrustRegionBoundaryOverflow` | verified |
| MR-04-05 | Acceptance cases MI-12 to MI-17 | MI-12 to MI-16 pass; MI-17 is `partial`; see the fixture table | partial |
| MR-05-01 | KKT block assembly and sign convention | `linalg.SaddlePointOperator`, `optimization.kkt_residual`, sign convention `L = f + lambda'(A x - b)` with `lambda = -4` for the MI-18 data (`test_kkt_equality_qp.EqualityQPTests.test_mi18_wrong_sign_is_detected`, `SaddleOperatorTests`) | verified |
| MR-05-02 | Schur complement and null-space solves for equality QP | `optimization.solve_equality_qp` with the `kkt`, `schur` and `nullspace` routes, `linalg.SchurComplementOperator`; 60 random problems against exact KKT solves (`EqualityQPTests`, `SaddleOperatorTests`) | verified |
| MR-05-03 | Inequality QP, active set | `optimization.solve_convex_qp` (ADR-0420): primal active set with a phase I, release of the most negative multiplier, deterministic ties, row scaling with the multipliers mapped back, exact Farkas and recession certificates (`infeasible_certified`, `unbounded_certified`; `suspected_infeasible` when the exact check fails), KKT records in scaled and unscaled form, a dual bound under a stated condition, nonunique solutions reported; checked against exact enumeration of the active subsets (`test_qp_active_set.RandomAgainstEnumerationTests`, `InfeasibleTests`, `UnboundedTests`, `DegenerateTests`, `ScalingTests`, `NonuniqueTests`). Small dense convex problems only. Not covered: a finiteness proof of the anti-cycling rule (Bland's rule is a result for the simplex method), warm starts, sparse data, nonconvex `H`, a SciPy or HiGHS comparison | partial |
| MR-05-04 | Infeasibility certificate for equalities | `linalg.analyze_equality_constraints`: rank, redundant consistent rows and a checked certificate `A'y = 0`, `b'y != 0`; complete pivoting on small dense problems, not QR or SVD (`ConstraintAnalysisTests`, MI-20) | verified |
| MR-05-05 | Saddle-point solvers on sparse systems | `linalg.solve_saddle_point_minres`: matrix-free MINRES with a block-diagonal split preconditioner, accepted by the unscaled residual (`SaddleMinresTests`, MI-22 on a chain system, not a Stokes discretization). A sparse direct LDL' of quasi-definite KKT matrices with a static ordering exists (`linalg.sparse_ldl_quasidefinite`; the MI-22 chain with a dual block `-I/2` at 3 and 2000 blocks, `test_sparse_factorization.QuasiDefiniteTests`). The zero dual block of MI-22 itself is not quasi-definite and is refused by that LDL', not factored | partial |
| MR-05-06 | Fixtures MI-18 to MI-22 | All five pass (MI-19 since ADR-0420); see the fixture table | verified |
| MR-06-01 | SQP | Not implemented. The inequality QP of ADR-0420 is the subproblem solver an SQP method needs; ADR-0421 does not include SQP | proposed |
| MR-06-02 | Primal-dual interior point | `optimization.minimize_interior_point` (ADR-0421): slack form, inertia check with recorded shifts, fraction to the boundary, convergence decided on the original KKT residual. Verified for the tested class: small dense problems with exact Hessians, the convex fixtures MI-23 to MI-27, two nonconvex ones, 20 random convex QPs against exact enumeration (`test_interior_point.FixtureTests`, `QuadraticProgramEnumerationTests`, `ReviewFixTests`). Not covered: matrix-free and sparse solves, adaptive barrier updates | verified |
| MR-06-03 | Merit function, line search, restoration, infeasibility handling | l1 merit with an Armijo model, and rejection of trials outside the domain (`test_interior_point.FailureSemanticsTests`, MI-29); a certificate for affine rows verified in exact rational arithmetic (`infeasible_certified`; a vector that passes only compensated sums, or a nonlinear system, gives `suspected_infeasible`; MI-27). No restoration phase, no second-order correction, no filter | partial |
| MR-06-04 | Constraint scaling inside the solvers | `minimize_interior_point(constraint_scaling="row_norm")` with the `numerics.ConstraintScaling` map back, scaled and unscaled residuals with the divisors from the scaled multipliers, and an objective scale inside the solve (`test_interior_point.ScalingTests`, `FixtureTests.test_tiny_row_needs_scaling`). No variable scaling inside the iteration; the variable scales enter the scaled stationarity only | partial |
| MR-06-05 | Fixtures MI-23 to MI-30 | All eight pass; for MI-28 and MI-30 the diagnostics are tested and no derivative is offered (`derivative_claim == "none"`), so there is no derivative refusal to test | verified |
| MR-07-01 | Implicit tangent, residual form | `numerics.residual_implicit_tangent`; `tests/test_implicit_derivatives.py` (green); m11 oracle MI-36 | verified |
| MR-07-02 | Implicit adjoint, residual form | `numerics.residual_implicit_adjoint`; `tests/test_implicit_derivatives.py` (green) | verified |
| MR-07-03 | Linear tangent and adjoint | `tests/test_implicit_derivatives.py` (green) | verified |
| MR-07-04 | Implicit certificate fields for KKT systems | `numerics.SolutionDerivativeCertificate` (ADR-0422): KKT residual components, active and weakly active sets, scaled margins, inertia with its reliability flag, a second-order flag, a condition estimate labelled a lower bound, independent tangent and adjoint residuals, factorization and solve counts, regularization 0, assumptions (`test_solution_derivatives.RecordChecksTests`, `ConditionEstimateTests`, `MI31RidgeTests.test_mi_31_certificate_fields`). An operator route and a rank estimate for large systems are not included | partial |
| MR-07-05 | Adapter from a nonlinear-program result to a residual map | Not done: the record and the callables of `numerics.kkt_solution_map` are explicit. `NLPResult` carries the point, the multipliers, the slacks, the active-set labels and the diagnostics such an adapter needs | proposed |
| MR-07-06 | Finite-difference re-solve validation helper | `numerics.finite_difference_study` (step grid 1e-1 to 1e-7 scaled to `theta`, plateau, one-sided gap, branch and acceptance hooks); `test_solution_derivatives.FiniteDifferenceHelperTests`, and the MI-31, MI-33 and MI-35 tests | verified |
| MR-07-07 | Bilevel objective wrapper | `numerics.BilevelObjective` (outer value and gradient, inner status propagation, a KKT-accuracy gate, a budget, separate counts); `test_solution_derivatives.BilevelTests`. The opt-in regularized approximation is not implemented | partial |
| MR-07-08 | Batched directions and factor reuse | One factorization per solution map is reused by every `jvp` and `vjp` (counts in the certificate; `test_solution_derivatives.MI31RidgeTests`). A batched API is not provided | partial |
| MR-07-09 | Dot-product and Taylor checks as shared helpers | m11: `tests/linalg_helpers.py` adds them to the test tree | verified |
| MR-07-10 | Gradient provider for implicit and ODE routes | Audit: partial | proposed |
| MR-07-11 | Fixtures MI-31 to MI-36 | All six pass; see the fixture table | verified |
| MR-08-01 | Reduced functional, reduced gradient, residual model, state-solve result | `inverse.ReducedFunctional`, `ReducedGradient`, `ResidualModel`, `StateSolveResult` (ADR-0423): separate state and adjoint counts, state and adjoint residuals recomputed from products, a cache keyed on type and value (`test_reduced_functional.CacheTests`, `Mi37PoissonControlTests`, `StateAcceptanceTests`). Verified for the dense, tridiagonal and RK4 cases tested; CSR appears only as the `matvec` inside the hand-written bar model of MI-39, not through `affine_residual_model`, so no CSR coverage is claimed. A Newton-Krylov state solver with an approximate preconditioner is not included | verified |
| MR-08-02 | Adaptive steps, events and resets in the RK4 adjoints | `inverse.Rk4ReducedFunctional` wraps the fixed-step adjoint with checkpoint intervals (`test_reduced_functional.Mi40OdeIdentificationTests`); adaptive steps, events and resets are not covered | proposed |
| MR-08-03 | Event sensitivity, transversality, grazing | `numerics` event adjoints; `tests/test_gradient_provider.py` route tests (green) | proposed |
| MR-08-04 | RK4 adjoint and checkpointing | `numerics.rk4_adjoint_gradient`; `tests/test_gradient_provider.py` (green) | verified |
| MR-08-05 | Gauss-Newton Hessian action operator and posterior covariance | `inverse.GaussNewtonOperator` (symmetric operator from Jacobian products and covariance solves, counts of `J` and `J'` apart), columns checked against an exact `Fraction` Hessian (`test_goal_posterior.OperatorTests`); goal variance by CG or MINRES (`DenseExactTests`, `Mi41Tests`) (ADR-0424). Not covered: a posterior covariance matrix or a goal matrix `C H^-1 C'` (see `qoi_posterior_covariance`) and sampling | partial |
| MR-08-06 | Laplace approximation | `inference.laplace_fit`, `design.laplace_information_gain`; covered by `tests/test_benchmark_inference.py`. Not run here | proposed |
| MR-08-07 | Matrix-free goal covariance, linear and nonlinear | Linear: verified against exact `Fraction` values (`test_goal_posterior.DenseExactTests`, `Mi41Tests`, and `n = 10^4` in `LargeNoDenseTests`). Nonlinear: the Gauss-Newton value is labelled a Laplace approximation, and its gap to the true posterior variance of `G(m) = m^2` is demonstrated (`LabelTests.test_laplace_value_differs_from_the_quadrature_posterior`); no nonlinear posterior-variance estimator is provided | partial |
| MR-08-08 | Trace estimators, information gain, prior-whitened eigenvalue information gain | Audit: verified; not re-run here | proposed |
| MR-08-09 | Structured Gaussian source model and 4D-Var with Gauss-Newton covariances | Audit: verified; not re-run here | proposed |
| MR-08-10 | Fixtures MI-37 to MI-41 | All five pass; see the fixture table | verified |
| MR-09-01 | Manifold protocol | `optimization.Manifold`, `TransportManifold` and `HessianManifold` protocols, `check_retraction` (ADR-0389); `test_riemannian.ProtocolTests`, `RetractionCheckSmallStepTests` | verified |
| MR-09-02 | Sphere, Stiefel, SO(3), SPD, product manifolds | `EuclideanSpace`, `Sphere`, `Stiefel` (QR retraction with a positive diagonal, rank loss refused), `SpecialOrthogonal3` (Rodrigues retraction), `ProductManifold` (sum metric) and `SymmetricPositiveDefinite` (affine-invariant metric, exponential and quadratic retractions, a refused indefinite point, ADR-0425; `test_riemannian_spd_trust_region.MI45ScalarAndMatrixGeodesics`, `MetricAndGradient`, `TaylorChecks`): verified. A product with an SPD factor is refused. The polar retraction is not implemented | partial |
| MR-09-03 | Riemannian steepest descent, conjugate gradient, trust region | `riemannian_steepest_descent` and `riemannian_conjugate_gradient` (Polak-Ribiere plus or Fletcher-Reeves, projection transport, descent reset, Armijo along the retraction) are verified; no strong-Wolfe theory is claimed. `riemannian_trust_region` (Steihaug tangent subproblem, ratio test, optional negative-curvature escape) is verified on the sphere, Stiefel, SO(3), a product, Euclidean space and SPD (`test_riemannian_spd_trust_region.MI42SphereTrustRegion`, `MI43StiefelTrustRegion`, `OtherManifolds`, `KarcherMeans`; ADR-0425). A quasi-Newton method with transport is not implemented | partial |
| MR-09-04 | Fixtures MI-42 to MI-46 | All five pass (MI-45 since ADR-0425); see the fixture table | verified |
| MR-10-01 | Adam baseline | `optimization.stochastic` Adam; audit: verified; not re-run here | proposed |
| MR-10-02 | SGD, momentum SGD, SVRG, SAGA, projected SGD | `optimization.sgd_minimize`: plain, momentum, projected and Polyak-Ruppert-averaged SGD, `PowerDecayStep`, `box_gradient_mapping` (ADR-0390; `Mi47Tests`, `Mi48Tests`, `SgdRuleTests`); the result never claims `converged`. SVRG and SAGA are not implemented | partial |
| MR-10-03 | SAA fixed-batch wrapper and scenario provider with immutable sample identifiers | `optimization.ScenarioProvider`, `ScenarioSet`, `SampleAverageObjective`, `solve_saa`, `replicated_saa` (ADR-0390): identifiers and seeds independent of the executor and the worker count (serial, thread, and process with 2 workers); fidelity and units are labels, with no unit conversion; `ScenarioLineageTests`, `ReplicatedSaaTests` | verified |
| MR-10-04 | Failure accounting with no silent drop; streaming moments | Failed and nonfinite scenarios are counted under a declared rule (`Mi51Tests`). The means use exactly rounded `math.fsum` sums, not the streaming `RunningMoments` accumulators | partial |
| MR-10-05 | CVaR value, VaR, expected shortfall | `risk.conditional_value_at_risk`; `tests/test_risk_analysis.py` (green); m11: MI-49 values at three levels | verified |
| MR-10-06 | Mean-variance objective and gradient | `risk.mean_variance_objective` with the gradient in the scenario losses, for the scenario law and for an equally weighted sample (ADR-0391); `test_risk_cvar_dro.MeanVarianceTest` | verified |
| MR-10-07 | Bounded confidence sequences for stopping | Audit: verified; not re-run here | proposed |
| MR-10-08 | Fixtures MI-47 to MI-52 | MI-47 to MI-52 pass; see the fixture table | verified |
| MR-11-01 | Ellipsoid and box robust counterparts | `reliability.robust_affine_support`, `robust_affine_constraint`, `EllipsoidalUncertainty`, `BoxUncertainty` (ADR-0392): exact worst case of an affine constraint and its maximizing point (`test_robust_counterparts.EllipsoidTests`, `BoxTests`). Nonlinear sets and polytope support by linear programming are not implemented | verified |
| MR-11-02 | Finite-scenario minimax epigraph | `reliability.minimize_scenario_maximum` through the epigraph; local, `certified` is always false, and `converged` also needs a multiplier sum of 1 and a stationary `x` (`ScenarioMinimaxTests`); `reliability.sampled_worst_case` is a lower bound only (`SampledSearchTests`) | verified |
| MR-11-03 | Gaussian linear chance constraint | `reliability.normal_linear_chance_margin`; `tests/test_chance_constraints_and_rbdo.py` (green); m11: MI-54 (the library margin is the negative of the oracle margin, see notes) | verified |
| MR-11-04 | Distribution-free (Cantelli) chance margin | `reliability.distribution_free_chance_margin`; test module run green | verified |
| MR-11-05 | Scenario approach sample size and bounds | Audit: verified; not re-run here | proposed |
| MR-11-06 | One-sided Clopper-Pearson bound | `inference.clopper_pearson_bound`; m11: MI-58 smallest sample 2995, bound at 2994 and 2995 | verified |
| MR-11-07 | Zero-failure sample size as a named function | `inference.zero_failure_sample_size` (ADR-0392): `n = 2995` for 0.95 and 1e-3, exact ties decided in fractions for `n <= 4096`, no neighbour search from `2^53` on (`ZeroFailureTests`) | verified |
| MR-11-08 | Total-variation and KL ambiguity DRO, Wasserstein DRO, simplex projection | Total-variation (L1) and Kullback-Leibler ambiguity: `risk.worst_case_expectation_tv` and `worst_case_expectation_kl` (ADR-0391; `TotalVariationTest`, `KLTest`, `KLSmallRadiusTest`). Wasserstein DRO is not implemented; the radius is an input and is not calibrated | partial |
| MR-11-09 | Fixtures MI-53 to MI-58 | MI-53 to MI-58 pass; see the fixture table | verified |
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

Owner is the work package that implements the fixture's subject (m01 to m11
in the first wave, m12 to m19 in the second). `pass` means this checkout has a routine that answers the fixture and the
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
| MI-06 | m01 | sparse storage worked example of the specification | `mi_06` | test_linalg_sparse.Mi06FixtureTests | pass |
| MI-07 | m03 | SPD ``A = [[4, 1], [1, 3]]``, ``b = (1, 2)``, ``x = (1/11, 7/11)`` | `mi_07` | LibraryAgreementTest.test_mi_07_conjugate_gradient_and_preconditioned_variant; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi07_exact_fractions_plain_and_jacobi; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi07_zero_rhs_and_exact_start_no_iterations | pass |
| MI-08 | m03 | symmetric indefinite ``[[0, 1], [1, 0]]``, ``b = (2, 3)`` | `mi_08` | LibraryAgreementTest.test_mi_08_minres_on_an_indefinite_system; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_cg_refuses_indefinite_swap_matrix; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_negative_curvature_on_first_direction; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_zero_curvature_diag_one_minus_one | pass |
| MI-09 | m02 | nonnormal ``A = [[1, 10, 0], [0, 1, 10], [0, 0, 1]]`` | `mi_09` | test_linalg_gmres.Mi09NonNormalTests | pass |
| MI-10 | none in this wave | rectangular ``A = [[1, 0], [0, 1], [1, 1]]``, ``b = (1, 2, 4)`` | `mi_10` | LibraryAgreementTest.test_mi_10_least_squares_plain_damped_and_rank_deficient | pass |
| MI-11 | m02, m03, m18 | the Krylov test matrices of document 03 | `mi_11` | test_linalg_gmres.ExactAgreementTests; test_linalg_gmres.ScalingTests; test_linalg_gmres.PreconditionerTests; test_linalg_gmres.RestartTests; test_linalg_minres_preconditioned.PreconditionedMinresTests.test_indefinite_shifted_tridiagonal_with_spd_scaling; test_linalg_minres_preconditioned.PreconditionedMinresTests.test_ill_conditioned_diagonal_and_extreme_scaling; test_linalg_minres_preconditioned.PreconditionedMinresTests.test_preconditioner_contract_refusals; test_incomplete_factorization.NearDependentArnoldiTests | pass |
| MI-12 | m05 | ``f = 1/2 x' diag(1, 10, 100) x - b'x``, ``b = (1, 2, 3)`` | `mi_12` | test_lbfgs_box.QuadraticFixtureTests.test_mi12_solution_objective_and_scaled_residual | pass |
| MI-13 | m05 | ``f = 1/2 //x - (2, -1)//^2`` on ``[0, 1]^2`` | `mi_13` | test_lbfgs_box.ProjectedResidualTests.test_mi13_solution_signs_and_zero_residual; test_lbfgs_box.ProjectedResidualTests.test_wrong_sign_at_a_bound_is_not_kkt | pass |
| MI-14 | m06 | ``f = -x^2/2`` at ``x = 1``, trust radius ``1/2`` | `mi_14` | test_operator_least_squares.TestMI14TrustRegionAudit | pass |
| MI-15 | m06 | residual ``r(x) = (x^2 - 4, x - 2)``, ``x0 = 1`` | `mi_15` | test_operator_least_squares.TestMI15 | pass |
| MI-16 | m05, m06 | Rosenbrock, extended Rosenbrock, ill-scaled quadratic, rank-deficient LS | `mi_16` | test_lbfgs_box.BenchmarkFunctionTests; test_operator_least_squares.TestMI16LeastSquares | pass |
| MI-17 | m05 | ``n = 10^5`` diagonal quadratic, operator only | `mi_17` | test_lbfgs_box.LargeScaleTests.test_mi17_four_thousand_unknowns_fast_tier; test_operator_least_squares.TestMatrixFree.test_matrix_free_n_10000 | partial |
| MI-18 | m04 | equality QP ``H = diag(2, 4)``, ``q = 0``, ``A = (1, 1)``, ``b = 3`` | `mi_18` | test_kkt_equality_qp.EqualityQPTests.test_mi18_every_route; test_kkt_equality_qp.EqualityQPTests.test_mi18_wrong_sign_is_detected; test_kkt_equality_qp.EqualityQPTests.test_multiplier_is_minus_the_sensitivity; test_kkt_equality_qp.SaddleOperatorTests.test_schur_complement_against_exact_inverse | pass |
| MI-19 | m12 | ``min 1/2 //x - (2, 0)//^2`` subject to ``x1 + x2 <= 1`` | `mi_19` | test_qp_active_set.Mi19Tests | pass |
| MI-20 | m04 | inconsistent and redundant equality constraints | `mi_20` | test_kkt_equality_qp.ConstraintAnalysisTests; test_kkt_equality_qp.EqualityQPTests.test_mi20_inconsistent_equalities; test_kkt_equality_qp.EqualityQPTests.test_mi20_redundant_consistent_nonunique_multipliers | pass |
| MI-21 | m04 | indefinite ``H = diag(-1, 2)`` with the constraint ``x1 = 0`` | `mi_21` | test_kkt_equality_qp.EqualityQPTests.test_mi21_cg_is_not_applicable_to_the_whole_kkt_matrix; test_kkt_equality_qp.EqualityQPTests.test_mi21_indefinite_hessian_positive_on_null_space; test_kkt_equality_qp.EqualityQPTests.test_mi21_same_hessian_without_constraints_is_unbounded; test_kkt_equality_qp.EqualityQPTests.test_mi21_unbounded_along_a_constrained_direction | pass |
| MI-22 | m04, m19 | manufactured sparse saddle system, block-diagonal preconditioning | `mi_22` | test_kkt_equality_qp.SaddleMinresTests; test_sparse_factorization.QuasiDefiniteTests.test_mi22_construction_with_a_dual_block; test_sparse_factorization.QuasiDefiniteTests.test_larger_kkt_system_without_dense_storage | pass |
| MI-23 | m12, m13 | ``min (x - 2)^2`` subject to ``x <= 1`` | `mi_23` | test_qp_active_set.Mi23Tests; test_interior_point.FixtureTests.test_mi23_active_inequality; test_interior_point.ProblemModelTests.test_sign_convention_residual_at_the_exact_points | pass |
| MI-24 | m12, m13 | ``min x^2 + y^2`` subject to ``x + y = 1``, ``L = f + lambda c`` | `mi_24` | test_interior_point.FixtureTests.test_mi24_equality_multiplier_sign; test_qp_active_set.EqualityMixTests.test_mi24_with_inactive_inequality | pass |
| MI-25 | m13 | ``min (x - 2)^2 + y^2`` on ``x^2 + y^2 <= 1`` | `mi_25` | test_interior_point.FixtureTests.test_mi25_nonlinear_active_constraint; test_interior_point.ProblemModelTests.test_lagrangian_hessian_of_mi25_is_two_plus_two_nu | pass |
| MI-26 | m13 | ``min x^2`` subject to ``x^2 = 1`` | `mi_26` | test_interior_point.FixtureTests.test_mi26_two_local_roots_no_uniqueness_claim | pass |
| MI-27 | m12, m13 | ``min x^2`` subject to ``x >= 1`` and ``x <= 0`` | `mi_27` | test_qp_active_set.InfeasibleTests; test_interior_point.FixtureTests.test_mi27_infeasible_pair_has_a_checked_certificate; test_interior_point.FixtureTests.test_mi27_equality_pair_and_exact_certificate_of_non_dyadic_data; test_interior_point.FixtureTests.test_feasible_linear_system_gets_no_certificate; test_interior_point.FixtureTests.test_tampered_certificates_are_refused | pass |
| MI-28 | m13 | ``min x^2`` subject to ``x^2 = 0`` | `mi_28` | test_interior_point.FixtureTests.test_mi28_singular_jacobian_is_reported | pass |
| MI-29 | m13 | ``min -log x`` on ``0 < x <= 2`` | `mi_29` | test_interior_point.FixtureTests.test_mi29_trial_outside_the_domain_is_rejected | pass |
| MI-30 | m13 | redundant constraints, a weakly active bound, tiny scaled rows | `mi_30` | test_interior_point.FixtureTests.test_mi30_redundant_rows_weak_bound_and_row_scaling; test_interior_point.FixtureTests.test_tiny_row_needs_scaling | pass |
| MI-31 | m14 | ridge ``min 1/2 (x - theta)^2 + lambda x^2 / 2`` | `mi_31` | test_solution_derivatives.MI31RidgeTests; test_solution_derivatives.BilevelTests.test_mi_31_value_and_gradient | pass |
| MI-32 | m14 | ``min (x1^2 + x2^2)/2`` subject to ``x1 + x2 = theta`` | `mi_32` | test_solution_derivatives.MI32EqualityTests | pass |
| MI-33 | m14 | ``min (x - theta)^2 / 2`` subject to ``x >= 0`` | `mi_33` | test_solution_derivatives.MI33BoundTests | pass |
| MI-34 | m14 | ``min (x - theta)^4``; singular inner Hessian | `mi_34` | test_solution_derivatives.MI34SingularTests | pass |
| MI-35 | m14 | ``min //x - (theta, 0)//^2 / 2`` subject to ``//x//^2 <= 1`` | `mi_35` | test_solution_derivatives.MI35CircleTests | pass |
| MI-36 | m14 | nonsymmetric residual ``R(z, theta) = A(theta) z - b`` | `mi_36` | test_solution_derivatives.MI36NonsymmetricTests | pass |
| MI-37 | m15 | 1D Poisson control, ``-u'' = m sin(pi x)``, ``u(0) = u(1) = 0`` | `mi_37` | test_reduced_functional.Mi37PoissonControlTests | pass |
| MI-38 | m15 | distributed thermal inverse problem on three nodes, all exact | `mi_38` | test_reduced_functional.Mi38ThermalInverseTests | pass |
| MI-39 | m15 | static bar with an end load, compliance and its gradient | `mi_39` | test_reduced_functional.Mi39StaticBarTests | pass |
| MI-40 | m15 | ODE parameter identification, ``x' = -a x``, fixed-step RK4 | `mi_40` | test_reduced_functional.Mi40OdeIdentificationTests | pass |
| MI-41 | m16 | linear Gaussian posterior with a goal | `mi_41` | test_goal_posterior.Mi41Tests; test_goal_posterior.LowRankTests; test_goal_posterior.LargeNoDenseTests.test_ten_thousand_unknowns; test_goal_posterior.DenseExactTests; test_goal_posterior.AnisotropicPriorTests; test_goal_posterior.AssumptionTests; test_goal_posterior.LowRankAccountingTests | pass |
| MI-42 | m07, m17 | Rayleigh quotient ``f = x'Dx`` on the sphere, ``D = diag(1, 2, 5)`` | `mi_42` | test_riemannian.MI42SphereRayleighTests; test_riemannian_spd_trust_region.MI42SphereTrustRegion | pass |
| MI-43 | m07, m17 | Stiefel PCA ``f = -tr(X'CX)``, ``C = diag(5, 3, 1)``, ``p = 2`` | `mi_43` | test_riemannian.MI43StiefelPCATests; test_riemannian_spd_trust_region.MI43StiefelTrustRegion | pass |
| MI-44 | m07, m17 | SO(3) orthogonal Procrustes ``f = //R - R0//_F^2 / 2`` | `mi_44` | test_riemannian.MI44ProcrustesTests; test_riemannian_spd_trust_region.OtherManifolds.test_so3_procrustes | pass |
| MI-45 | m17 | SPD manifold with the affine-invariant metric | `mi_45` | test_riemannian_spd_trust_region.MI45ScalarAndMatrixGeodesics; test_riemannian_spd_trust_region.MetricAndGradient | pass |
| MI-46 | m07, m17 | product manifold ``S^1 x R^2`` with a cross-coupled objective | `mi_46` | test_riemannian.MI46ProductTests; test_riemannian_spd_trust_region.OtherManifolds.test_product_sphere_times_euclidean_mi46 | pass |
| MI-47 | m08 | ``xi in {-1, 3}`` equiprobable, ``f = (x - xi)^2/2`` | `mi_47` | test_sgd_saa.Mi47Tests | pass |
| MI-48 | m08 | ``x in [0, 1]``, ``xi in {2, 4}`` equiprobable, ``f = (x - xi)^2/2`` | `mi_48` | test_sgd_saa.Mi48Tests | pass |
| MI-49 | m09 | CVaR of the losses ``(0, 1, 4, 10)`` with equal weights | `mi_49` | LibraryAgreementTest.test_mi_49_conditional_value_at_risk; test_risk_cvar_dro.CVaRRepresentationTest.test_mi49_fractional_tail_value_is_eight; test_risk_cvar_dro.CVaRRepresentationTest.test_agrees_with_measures_and_exact_on_random_scenarios | pass |
| MI-50 | m08 | linear regression, exact mean-loss gradient | `mi_50` | test_sgd_saa.Mi50Tests | pass |
| MI-51 | m08 | failed and nonfinite samples are counted, never dropped silently | `mi_51` | test_sgd_saa.Mi51Tests | pass |
| MI-52 | m08 | worker-count invariance of sample identifiers and aggregates | `mi_52` | test_sgd_saa.ScenarioLineageTests | pass |
| MI-53 | m10 | exact robust counterparts of an affine constraint | `mi_53` | test_robust_counterparts.EllipsoidTests.test_mi53_ellipsoid_worst_case_exact; test_robust_counterparts.EllipsoidTests.test_mi53_box_worst_case_exact; test_robust_counterparts.BoxTests | pass |
| MI-54 | m10 | Gaussian linear chance constraint | `mi_54` | LibraryAgreementTest.test_mi_54_gaussian_chance_margin; test_robust_counterparts.GaussianChanceMarginTests | pass |
| MI-55 | m10 | finite-scenario minimax ``min_x max((x - 1)^2, (x + 1)^2)`` | `mi_55` | test_robust_counterparts.ScenarioMinimaxTests; test_robust_counterparts.SampledSearchTests | pass |
| MI-56 | m09 | total-variation (L1) ambiguity, ``p = (1/2, 1/2)``, ``L = (0, 10)`` | `mi_56` | test_risk_cvar_dro.TotalVariationTest | pass |
| MI-57 | m09 | KL ambiguity, ``p = (1/2, 1/2)``, ``L = (0, 10)`` | `mi_57` | test_risk_cvar_dro.KLTest | pass |
| MI-58 | m10 | zero-failure sample size, ``delta = 0.05``, ``eps = 10^-3`` | `mi_58` | LibraryAgreementTest.test_mi_58_zero_failure_sample_size; test_robust_counterparts.ZeroFailureTests | pass |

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
MI-07 plain and Jacobi-preconditioned CG, zero right-hand side, and the exact
starting point (through `ConjugateGradientAuditTests`); MI-08 MINRES and the
refusal of `conjugate_gradient` on negative and on zero curvature; MI-10 plain,
damped and rank-deficient least squares; MI-49 values at the stated levels and
the fractional tail; MI-54 the margin at the stated data and, through the
robust-counterpart tests, zero variance, a singular covariance and the epsilon
extremes; MI-58 the smallest sample size, the bounds at 2994 and 2995 and the
repeated-validation coverage. MI-16 passes with the least-squares part, where
the rank-deficient problem makes no claim about rank or uniqueness. MI-11 is
`pass` since ADR-0426: the nonsymmetric, indefinite, ill-conditioned and scaling
parts are compared, and near-dependent Arnoldi vectors are compared on five
matrices with an exact rational residual of every returned iterate. MI-17 is `partial`: the default tier runs n = 4000
(L-BFGS) and n = 10^4 (Levenberg-Marquardt); the n = 10^5 cases run in the
slow tier (`PROBSTAT_SLOW=1`), which the default run skips, and a skip is not a
pass.

Fixture status totals (58 fixtures): before the first wave of packages, 11
`pass`, 0 `partial` and 47 `not implemented`; after the first wave, 35 `pass`,
2 `partial` (MI-11, MI-17) and 21 `not implemented`; after the second wave (m12
to m19), 57 `pass`, 1 `partial` (MI-17) and 0 `not implemented`. MI-19, MI-23 to MI-41 and
MI-45 moved from `not implemented` to `pass`, and MI-11 from `partial` to `pass`.
MI-17 stays `partial`: the `n = 10^5` cases run in the slow tier only.

## Packages of wave 1

Each package ran its own test module. The counts below are from
`python -m unittest <module>` under Python 3.12.1 in this checkout, with
`PYTHONPATH="src;tests"`, after the packages were merged. The notes on negative
controls record wrong variants that were applied to a copy of the code one at a
time and restored; none is in the repository.

### m01: sparse storage (ADR-0383)

Module `linalg.sparse`; tests `tests/test_linalg_sparse.py`: 58 tests, OK, 2
skipped (the slow-tier cases at n = 10^5). Fixture MI-06 passes. Negative
controls that each failed at least one test: a wrong sign in the scatter
product, duplicates overwritten instead of summed, a transpose that visits the
rows in reverse, a shift that never inserts the diagonal, a Kronecker column
stride of `m_b` instead of `n_b`, a Poisson diagonal of 3, a bar that keeps the
fixed node, a column selection that ignores the requested order. Open: SciPy
interoperability and the sparse factorization are deferred; the 2D eigenmodes
are checked at 32^2 only.

### m02: restarted GMRES (ADR-0384)

Module `linalg.gmres`; tests `tests/test_linalg_gmres.py`: 47 tests, OK, 1
skipped (n = 10^5). MI-09 passes against exact rational routes: the solution
`(1, 2, 3)`, the exact least-squares minimizer over the Krylov space, and the
exact stagnation of GMRES(1) on a plane rotation. The transpose is never applied
(a test gives `rmatvec` a body that raises). Negative controls: the Givens sign
and a skipped projection fail 17 and 12 tests, reporting the recurrence estimate
fails 4, a missing back-mapping of the preconditioned correction fails 3, and
restoring a terminal breakdown fails 7 checks. Not implemented: left
preconditioning, a comparison with SciPy, and timings (operator counts only). The
callback stop is `cancelled` for this solver only.

### m03: preconditioned MINRES, CG audit, backward error (ADR-0385)

Modules `linalg.minres` and `linalg.krylov` (additive); tests
`tests/test_linalg_minres_preconditioned.py`: 36 tests, OK. MI-07 and MI-08 pass
against exact fractions. For `b = (2, 3)` the first curvature of CG on
`[[0, 1], [1, 0]]` is positive and the second negative in exact arithmetic, so
CG stops after one iteration. On the ill-conditioned diagonal of MI-11 the
preconditioned run converges and the unpreconditioned run reaches
`max_iterations` (reported, not asserted). Negative controls (counted over 32
tests at the time): a direction built from `v` instead of `z` failed 12, `alpha
= v'Az` 9, a beta without the square root 9, no true-residual confirmation 1, and
a `z` that is never updated 7. The gate-tightening branch is exercised only
through an invariant grid, not asserted to fire in a platform-independent case.

### m04: KKT linear algebra and equality-constrained QP (ADR-0386)

Modules `linalg.kkt` and `optimization.qp`; tests
`tests/test_kkt_equality_qp.py`: 47 tests, OK. MI-18, MI-20, MI-21 and MI-22
pass; MI-19 (inequality QP) is not implemented. The factorization is checked by
exact reconstruction of 420 random matrices of sizes 1 to 7 with exact inertia,
and `solve_equality_qp` against exact KKT solves on 60 random problems. MI-22 is
a chain system with a manufactured solution, not a Stokes discretization.
Negative controls: the sign of the right-hand side of the KKT system failed 5
tests, the sign of the dual shift 1, a pivot constant of 0 3, the inverse
row-scaling map of the multipliers 3, a wrong sign in the Schur right-hand side
6, a 2x2 pivot counted as two positive eigenvalues 2, disabled inconsistency
detection 4, and a Schur operator without the solve with `H` 7. Open:
inequality diagnostics, sparse factorizations and a setup timing.

### m05: L-BFGS and the projected box method (ADR-0387)

Modules `optimization.lbfgs` and `optimization.box_active_set`; tests
`tests/test_lbfgs_box.py`: 49 tests, OK, 1 skipped (n = 10^5). MI-12, MI-13 and
the optimizer parts of MI-16 pass; MI-17 is `partial`. Counts against
`minimize_bfgs` at the same tolerance are reported in the ADR and are not
asserted (Rosenbrock from `(-1.2, 1)`: 37 iterations for L-BFGS, 40 for BFGS).
The n = 10^5 case passed once in the slow tier. Negative controls: a
non-reversed second loop, `gamma = 1`, a residual without the division by `t`, no
projection, flipped KKT signs and a wrong damped curvature each failed at least
one test. Not implemented: L-BFGS-B, a trust-region variant, a finite-difference
gradient and SciPy parity.

### m06: matrix-free Levenberg-Marquardt, trust-region audit (ADR-0388)

Module `optimization.operator_least_squares`; tests
`tests/test_operator_least_squares.py`: 41 tests, OK, 1 skipped (n = 10^5).
MI-14 passes as an audit with no change to `steihaug_cg`; MI-15 and the
least-squares parts of MI-16 pass. The memory test uses two sizes and real
traced bytes (about 700 bytes per parameter). The product counts at two sizes
are a property of the fixture, not of the method. Negative controls: the sign of
the predicted reduction, an undamped square root, a missing `D^-1` in the
transpose product, an always-accepted step, a threshold of `1/4` for `3/4`, a
disabled dot test and others each failed at least one test; one variant (no
rounding floor) survives because the ratio rule already ends those runs as
`small_step`. One defect of existing code was found (see the findings table).
Not implemented: bounds, robust losses, a preconditioner for the inner solve,
Marquardt column scaling.

### m07: manifolds and Riemannian first-order methods (ADR-0389)

Modules `optimization.manifolds` and `optimization.riemannian`; tests
`tests/test_riemannian.py`: 62 tests, OK, 1 skipped (a large-sphere class in
the slow tier). MI-42, MI-43, MI-44 and MI-46 pass; MI-45 (SPD) is not
implemented. Of twelve negative controls ten were caught. Two were not: the
skipped transport of the old gradient is equivalent (only its projection enters
`beta`), and a naive `(1 - cos t)/t^2` coefficient has an error multiplied by
`t^2`, below `1e-16`. The conjugate gradient adds one quadratic-interpolation
trial to the Armijo search; the iteration and evaluation counts that motivated it
are in the ADR. Not implemented: the polar retraction, a Riemannian trust region
and quasi-Newton with transport.

### m08: stochastic gradient and SAA (ADR-0390)

Modules `optimization.sgd` and `optimization.saa`; tests
`tests/test_sgd_saa.py`: 57 tests, OK, 1 skipped (a slow-tier class). MI-47,
MI-48, MI-50, MI-51 and MI-52 pass. MI-52 covers serial, thread (1, 2 and 4
workers) and process (2 workers) runs and a checkpoint resumed after a crash in
one block. Eight negative controls were all detected (the SGD sign, a skipped
projection, the gradient-mapping sign, a refuse policy that silently excludes,
a partition missing from the seed, a gradient not divided by the total weight,
a lower bound taken as a maximum, and a penalty without a zero gradient). A
one-problem comparison at equal gradient calls of Adam, SGD and SAA is in the
ADR; there is no calibration study. Deferred: a confidence interval for the gap,
stopping by an independent validation gradient, variance reduction (SVRG, SAGA)
and multifidelity gradients.

### m09: CVaR forms and finite-scenario ambiguity sets (ADR-0391)

Modules `risk.optimization` and `risk.dro`; tests
`tests/test_risk_cvar_dro.py`: 46 tests, OK. MI-49, MI-56 and MI-57 pass. The
values of the three fixtures in the specification were correct as stated (CVaR 8;
worst weights `(0.3, 0.7)` and value 7, with 5 at radius 0 and 10 at radius 1).
The routines are compared with exact fraction tail filling, exhaustive
enumeration on a rational grid and 60- and 130-digit decimal solves. Eight
negative controls were each detected. Deferred: an epigraph LP solve inside an
optimizer, Wasserstein DRO and any calibration of the radius.

### m10: robust counterparts and zero-failure sample size (ADR-0392)

Modules `reliability.robust` and `inference.confidence`; tests
`tests/test_robust_counterparts.py`: 44 tests, OK. MI-53, MI-54, MI-55 and
MI-58 pass. Two defects of existing code were found and repaired, and a
difference between two sample-size functions is recorded (see the findings
table). Negative controls that each failed at least one test: the quantile taken
at `1 - eps`, the margin sign, `Lb` for `L'b`, a dropped radius, the box sign, a
box without the absolute value, a naive logarithm, a floor for a ceiling, a scale
that is not forwarded, and the sign of the epigraph objective. Not implemented:
nonlinear uncertainty sets, polytope support by linear programming and the
allocation of a joint-constraint epsilon.

### m11: variable scaling, contract helpers, oracles, ledger (ADR-0393)

Module `numerics.variable_scaling`; tests `tests/test_math_infra_contracts.py`
and `tests/test_benchmark_orbit.py` (`LinearizationCacheTest`): 62 tests, OK, 1
skipped, and 36 tests, OK, 1 skipped. MI-01 to MI-05 pass. The Hessian entry is
computed as `(s_i s_j) h`, so the scaled Hessian is symmetric bit for bit. The
maps do not overflow in intermediate products (tested with 1e200). Negative
controls (against a baseline of 34 tests at the time): a gradient map that
divides by `S` failed 4 tests, a Hessian scaled on rows only 8, a multiplier map
that ignores `omega` 4, a Jacobian that ignores `S` 7, a dense guard that patches
nothing 4, and a Taylor scan that replaces the supplied gradient by a finite
difference 4. A slow case runs LSQR on a 100000-point convolution under the
dense guard (skipped by default).

## Packages of wave 2

Each package ran its own test module. The counts below are from
`python -m unittest <module>` under Python 3.12.1 in this checkout, with
`PYTHONPATH="src;tests"`, after the packages were merged. Negative controls
(mutants) were applied to a copy of the code one at a time and restored; none
is in the repository.

### m12: inequality-constrained convex QP (ADR-0420)

Module `optimization.qp_active_set` and two repairs in `optimization.qp`; tests
`tests/test_qp_active_set.py`: 65 tests, OK. MI-19 and MI-23 pass, and so does
the QP version of MI-27 (an exact Farkas vector). The oracle enumerates every
active subset in `Fraction` arithmetic: 120 seeded positive definite and 120
positive semidefinite random problems agree with the solver, and a problem
without a KKT point is reported `infeasible_certified` with a vector that a check
written in the test accepts. Six negative controls (a wrong release test, the
most positive multiplier released, multipliers mapped back with `* s`, a
negated multiplier, the sign of the Farkas gap) each failed at least one test.
An independent review changed the unbounded status (it now needs an exactly
feasible base point), the start check (exact for the inequality rows) and the
tolerances (relative, no absolute floor); `ReviewFixTests` records it. Fuzz
runs of 3000 and 4000 problems were made outside the repository and cannot be
reproduced from the commit; in the first, 6 problems were `suspected_infeasible`
because their rows are parallel only up to rounding. Open: the finiteness of the
anti-cycling rule is not claimed (Bland's rule is a result for the simplex
method), `dual_lower_bound` for a singular `H` is an approximation, and there
are no warm start, no sparse data, no nonconvex `H` and no SciPy or HiGHS
comparison.

### m13: nonlinear program model and interior point (ADR-0421)

Modules `optimization.nlp` and `optimization.interior_point`; tests
`tests/test_interior_point.py`: 54 tests, OK. MI-23 to MI-30 pass. MI-28 and
MI-30 pass for the diagnostics (LICQ flag, rank, weakly active row, shifts), not
for a derivative: the solver offers none, and `derivative_claim == "none"` is
the whole refusal. MI-29 needs a trial outside the domain; from an ordinary
start the Newton step never leaves `x > 0`, so the test starts at `x = 1.99`
with a small multiplier and a large barrier parameter. Twenty random convex QPs
are compared with exact enumeration. 29 mutants were applied and all were
killed. A first draft of the merit model omitted the slack residual from the
predicted decrease of the violation; the stalls it caused were found by
comparison with a variant, fixed, and are now a regression test. Open: a tiny
objective without `objective_scale` still ends `converged` (see the findings
table); there are no restoration phase, second-order correction, filter, SQP,
adaptive barrier update, matrix-free linear solve or sparse path; a nonconvex
equality problem with a zero Lagrangian Hessian at the start backtracks a great
deal.

### m14: derivatives of KKT solution maps (ADR-0422)

Module `numerics.solution_derivatives`; tests
`tests/test_solution_derivatives.py`: 69 tests, OK. MI-31 to MI-36 pass against
exact `Fraction` oracles. Fourteen source mutants were applied: eleven failed a
test at once, two survived the first tests and led to new tests that now fail,
and one (the module's own symmetry check) is not detected because `linalg.kkt`
refuses the same matrix first. Three entries of the findings table come from
this package. Open: no operator route for a large KKT matrix, no regularized
approximation, no derivative of a barrier solution, no adapter from a
nonlinear-program result (MR-07-05), and the default scales and thresholds of the
active-set classification are conventions of this package, not taken from a
source.

### m15: reduced-space adjoint gradients (ADR-0423)

Module `inverse.reduced_functional`; tests `tests/test_reduced_functional.py`:
72 tests, OK. MI-37 to MI-40 pass. For MI-37 the gap to the continuous problem
falls with observed orders 2.0004, 2.0001 and 2.00003 (objective). The large
no-dense run is demonstrated at `n = 4095` with the entrywise `|A|` supplied; the
first version refused the same run from `n = 2047` on. Nine negative controls
(a gradient sign, a dropped `Q_m`, a dropped `R_m' p`, an untransposed adjoint
solve, a wrong adjoint right-hand side, a cache key that ignores `m`, a disabled
adjoint residual check, an unverified user solver, a Taylor helper using the
wrong remainder) each failed at least one test. The review fixes (D1 to D12) were
all in the new module: the cache key is the type and bit pattern, the tangent
route is a consistency check and not an independent derivative, and a goal
whose change is hidden by rounding is `unresolved`. Open: a Newton-Krylov state
solver, a time-dependent provider with events and adaptive steps, and automatic
detection of a changed mesh (`model_version` and `invalidate()` only).

### m16: Gauss-Newton operator and goal posterior variance (ADR-0424)

Module `inverse.goal_posterior`; tests `tests/test_goal_posterior.py`: 40 tests,
OK, 1 skipped (the memory check of the `n = 10^4` run, in the slow tier). MI-41
passes. The `n = 10^4` run is matrix-free and is compared with a Thomas solve.
The nonlinear Gauss-Newton value is labelled a Laplace approximation, and its
gap to the true posterior variance of `G(m) = m^2` is demonstrated. Open: no
SciPy comparison, the low-rank bound is not certified, one goal per call, and no
nonlinear posterior-variance estimator.

### m17: SPD manifold and Riemannian trust region (ADR-0425)

Modules `optimization.manifold_spd` and `optimization.riemannian_trust_region`;
tests `tests/test_riemannian_spd_trust_region.py`: 53 tests, OK. MI-45 passes;
the trust region also runs the sphere (MI-42), Stiefel (MI-43), SO(3) (MI-44)
and product (MI-46) problems, and Karcher means of two matrices are computed by
the trust region and by steepest descent. Ten mutants were applied; one (accept
every finite trial) survived the first tests and led to
`test_ratio_test_rejects_poor_steps`. The independent review found that the
first-order methods of `optimization.riemannian` used `project_tangent` as the
gradient; that is repaired (see the findings table). Open: quasi-Newton with
transport on SPD, other SPD metrics, a Grassmann quotient and a polar
retraction; the dense escape test is for small manifolds only.

### m18: incomplete factorization and SSOR preconditioners (ADR-0426)

Module `linalg.incomplete_factorization`; tests
`tests/test_incomplete_factorization.py`: 47 tests, OK, 1 skipped (the `n = 10^4`
solves, in the slow tier). MI-11 moves from `partial` to `pass`. ILU(0) of a
tridiagonal matrix equals the exact LU in `Fraction`, IC(0) of a tridiagonal SPD
matrix equals the exact Cholesky factor, and on the 2-D Poisson matrix `L U`
reproduces `A` on its pattern. A symmetric positive definite matrix with no
IC(0) factor (a Kershaw-type matrix, pivot -5 against the exact pivots 3, 5/3,
3/5, 1/3) is shifted and reported, or refused with `shift="none"`. Sixteen
mutants each failed at least one test. The measured study of
`preconditioner_study` is one run on 12 x 12 matrices (for example CG on 2-D
Poisson: 20 iterations without a preconditioner, 13 with IC(0)); it carries no
claim of general speedup. Two repairs of existing code came with this package
(see the findings table). Open: fill levels above zero, thresholded ILU,
modified IC, an ordering before the factorization, left preconditioning, a
comparison with SciPy; the shift schedule (`1e-3`, doubling) is a documented
choice and not Manteuffel's procedure.

### m19: sparse direct factorization (ADR-0427)

Module `linalg.sparse_factorization`; tests
`tests/test_sparse_factorization.py`: 49 tests, OK, 1 skipped (the numeric
natural and RCM factorizations of the 100 x 100 grid, in the slow tier). No MI
fixture is new; the arrow fill, the exact 5 x 5 Cholesky, the Poisson grid with
`n = 10^4`, the quasi-definite KKT system and the refusal of a non-SPD input are
tested, and the MI-22 construction with a dual block is factored directly.
Minimum degree is an explicit elimination-graph version (exact degrees, no
quotient graph) checked against a brute-force rule on 60 graphs.
Quasi-definiteness is certified by block Cholesky factors, because the sign
pattern of the pivots alone is not enough. Eight mutants each failed at least
one test. The review removed seven bibliography keys that had been added; the
works are cited in plain text as classical, not read. Open: LU for nonsymmetric
matrices, supernodal and multifrontal methods, approximate minimum degree,
nested dissection, numerical pivoting for general indefinite matrices,
iterative refinement, and a comparison with compiled libraries.

## Findings in existing code

| Where | Finding | State | Test or record |
|---|---|---|---|
| `inverse.benchmark_orbit.TwoBodyRangeModel` | The cached linearization was keyed on the point only: after a change of `mu`, `stations`, `times` or `steps_per_interval` at the same point, `jvp` and `vjp` returned the old sensitivities while `value` followed the change | fixed (ADR-0393); the key holds the point, `mu`, the stations, the times and the steps per interval; unchanged inputs give bit-identical results | `test_benchmark_orbit.LinearizationCacheTest` (four subtests fail on the old code) |
| `reliability.normal_linear_chance_margin` | The margin took `Phi^-1(1 - eps)`: for `eps <= 2^-54` the call raised, up to about 1.7e-16 it returned `Phi^-1(2^-53)`, and at `eps = 1e-15` it was off by about 1.25e-5 relative | fixed (ADR-0392); it uses `-Phi^-1(eps)`; for ordinary `eps` the output changes by at most about 9e-14 absolute | `test_robust_counterparts.GaussianChanceMarginTests` |
| `reliability.minimize_constrained` | Finite-difference steps of each inner BFGS solve were scaled by the size of that solve's start; an outer iterate near zero collapsed the step, the inner solver stopped at once and the penalty grew without bound | worked around (ADR-0392): the optional keyword `typical_scale` is forwarded to the inner solver, the default `None` keeps the old behaviour, so a direct call without it can still collapse | `test_robust_counterparts.ScenarioMinimaxTests.test_typical_scale_option_prevents_the_collapsed_difference_step` |
| `optimization.trust_region._boundary_tau` | `b*b - 4*a*c` overflowed once the product of the direction norm and the radius exceeded about 1e154, which made the next `steihaug_cg` call raise `radius must be finite` | fixed (ADR-0388); a common power-of-two rescaling above 1e50; results below that are bit-identical | `test_operator_least_squares.TestTrustRegionBoundaryOverflow` |
| `reliability.success_run_sample_size` against `inference.zero_failure_sample_size` | They agree for ordinary `eps` and differ for very small `eps`: at confidence 0.999999 and `eps = 1e-9` the first gives 13815510942 and the second 13815510552 (equal to an 80-digit decimal oracle). The first takes the reliability `1 - eps` as a float argument, and that float is not `1 - 1e-9` | open, not changed (ADR-0392): a limit of the argument interface, not an arithmetic error; the function is exact for the float it receives | `test_robust_counterparts.ZeroFailureTests.test_agreement_with_success_run_and_its_rounding_difference` |
| `tests/linalg_helpers.py`, `RemainderTable.window_slope` | It dropped NaN slopes silently; they appear where a remainder is exactly zero, so a window that is half exact zeros reported the slope of the other half | fixed (ADR-0426): a `RuntimeWarning` names the dropped indices, `strict=True` refuses, `window_report` returns the used and dropped indices; the value on a window without NaN is unchanged | `test_incomplete_factorization.WindowSlopeTests` |
| `numerics` derivative routes | A NaN-returning objective at a finite point is not refused: `gradient(lambda x: nan * x[0], [1.0])` returns `(nan,)`, and `jacobian`, `jacobian_vector_product`, `value_and_vjp` and `value_and_hvp` return NaN results without refusal. `residual_implicit_tangent` does refuse a NaN residual ("residual must be finite"). The NaN-callback part of MI-05 is covered for the Krylov routines and `adjoint_test`, not for these routes | open, pre-existing; the new `numerics.kkt_solution_map` refuses a NaN callback (`nonfinite`) | `test_solution_derivatives.RecordChecksTests.test_nan_gradient_is_refused_as_nonfinite` (new module only) |
| `linalg.minres` and the older Krylov routines (`krylov._CONVERGED_REASONS`: `conjugate_gradient`, `cgls`, `lsqr`, `lsmr`, `minres`) | A callback stop reported `converged = True` whatever the residual: `minres(sparse_poisson_1d(30), [1.0] * 30, callback=lambda k, x, r: k >= 2)` has a true residual above `0.5 sqrt(30)`. `gmres` did not do this | fixed (ADR-0426, a behaviour change): `"callback"` is removed from the converged reasons, so `converged = False`; `stop_reason`, `status` and `stopped_by_callback` are unchanged | `test_incomplete_factorization.CallbackConvergedTests`, `test_linalg_minres_preconditioned.CallbackStatusTests` |
| `optimization.solve_equality_qp` (`method="auto"`) | The Schur route was taken whenever a Cholesky factor of `H` existed, also for a numerically singular `H`: `H = [[2,-2,0],[-2,4,2],[0,2,2]]`, `A = [[0,3,-2],[2,-3,3],[0,0,-2]]`, `b = 0` gave status `stagnation` and a point with equality violation 0.244, while the only feasible point is `x = 0` | fixed (ADR-0420): the Schur route needs the smallest squared Cholesky pivot above `sqrt(eps)` times the largest, otherwise the KKT route is used (the reproducer now gives `x = 0`, `converged`); an explicit `method="schur"` is unchanged | no dedicated regression test; the reproducer is recorded in ADR-0420 and was run again for this ledger |
| `optimization.kkt_residual` (equality scale) | The scaled equality residual `//Ax - b// / max(//A// //x//, //Ax//, //b//)` is rounding noise for `b = 0` and `x` near `1e-16`, so a correct solution was `stagnation` (`H = I`, `q = (1, 3)`, `A = [[1,-1],[0,-1]]`, `b = 0`: scaled equality 0.5) | fixed (ADR-0420): the scale includes the unit-consistent length `//q// / //H//` times `//A//`; that problem is now `converged` | no dedicated regression test; the reproducer is recorded in ADR-0420 and was run again for this ledger |
| `optimization.riemannian._gradient_of` (`riemannian_steepest_descent`, `riemannian_conjugate_gradient`, `check_gradient`) | It took `project_tangent` as the Riemannian gradient, which is wrong for a manifold whose metric is not the ambient one (SPD, `P sym(G) P`): a run reported `converged` at a true gradient norm 58 times the tolerance, and `check_gradient` flagged a correct gradient with relative error 8. On the two-matrix Karcher problem from `3I` it ended "converged" after 1637 iterations at a true norm of 5.8e-7, and from `diag(40, 0.05)` it stagnated at distance 34 | fixed (ADR-0425): `manifold.riemannian_gradient` is used when the manifold has it, else `project_tangent` as before; sphere, Stiefel, SO(3), Euclidean and their products are `repr`-identical before and after; a product with such a component is refused | `test_riemannian_spd_trust_region.RobustnessFixes.test_first_order_methods_use_the_riemannian_gradient_on_spd`, `test_check_gradient_accepts_the_exact_gradient_on_spd`, `test_first_order_results_are_unchanged_on_embedded_manifolds`, `test_first_order_methods_refuse_a_product_with_an_spd_block` |
| `optimization.riemannian._tangent_basis` | The Gram-Schmidt threshold `1e-8` is absolute and finds no direction at `P = 1e9 I` of the SPD manifold, so the dense Hessian of `riemannian_hessian_eigenvalues` and of the escape test failed at that scale | fixed for the SPD manifold (ADR-0425): the manifold's own `tangent_basis` is used when it has one; the generic path and its absolute threshold are unchanged (a relative threshold was not added, to keep the edit minimal) | `test_riemannian_spd_trust_region.RobustnessFixes.test_tangent_basis_is_orthonormal_in_the_metric`, `test_escape_test_works_at_a_large_scale` |
| `numerics.residual_implicit_tangent` on the minimum-map residual `min(u, u - theta)` at `theta = 0` (an independent-review finding of ADR-0422) | It returns the tangent `-0.0` with `certified=True`: forward-mode differentiation follows the branch that Python's `min` picks at the tie, a silent one-sided value. The residual does encode complementarity here, unlike `u - theta` | open, pre-existing, outside the scope of ADR-0422 (`implicit_derivatives.py` not edited); the new `kkt_solution_map` refuses the same kink as `nondifferentiable` | none |
| `numerics.residual_implicit_tangent` on MI-33 with `F = u - theta` at `theta = 0` | It returns `du = 1.0`, the correct derivative of that smooth equation; the kink belongs to the complementarity of the inequality problem, which this residual does not encode | recorded, not a defect (ADR-0422, decision 6); `implicit_derivatives.py` not edited | `test_solution_derivatives.MI33BoundTests.test_existing_residual_route_differentiates_another_map` |
| `numerics.kkt_solution_map` (new module) | The condition estimate of the KKT matrix is a lower bound (a Hager-type estimator, classical, not read), not an upper bound; the default scales and thresholds of the active-set classification are conventions of this package | recorded, labelled in the certificate (`SolutionDerivativeCertificate`) and in ADR-0422 | `test_solution_derivatives.ConditionEstimateTests` |
| `optimization.minimize_interior_point` (new module), tiny objective | `min 1e-10 (x - 2)^2`, `x <= 1` from `x0 = -3` without `objective_scale` ends `converged` at `x = -3.45`, because the gradient (`1e-9`) is below the tolerance `1e-8` everywhere. A test that refused it would also refuse a problem that starts within the tolerance of its solution | open by design (ADR-0421): the result's `message` says that the stationarity test is vacuous and asks for `objective_scale`; with `objective_scale = 1e10` the method reaches `x = 1`. No automatic objective scaling | `test_interior_point.ReviewFixTests.test_objective_scale_scales_every_component` (the scaled run; the unscaled case is documented, not refused) |
| `linalg.symmetric_indefinite_factorization` (read for the interior point) | It raises `ValueError` for a matrix that is asymmetric beyond `1e-12` relative, so a caller must symmetrize a Hessian; the solver refuses an asymmetric Hessian first (`invalid_structure`) | recorded, not a defect | none |
| `linalg.analyze_equality_constraints` and exact certificates | Exact certificates need care with decimal data: `0.1` and `0.1 + 1 ulp` are not parallel, so `solve_convex_qp` reports `suspected_infeasible` for such rows; the analysis routine is tolerance-based | recorded (ADR-0420), unchanged | `test_qp_active_set.InfeasibleTests` |
| `reliability.normal_linear_chance_margin` and the specification | The library margin is the margin of `P(a'x <= b) >= 1 - eps` and is non-negative when feasible; the oracle of MI-54 uses the opposite sign (`a + b'mu + z sqrt(b'Sigma b)`, non-positive when feasible) | recorded, not a defect; the test maps one to the other with bound `-a` | `LibraryAgreementTest.test_mi_54_gaussian_chance_margin` |

Where the specification names a fixture without data (for example MI-11 and
MI-36), the oracle module fixes concrete data and derives the values; the data
are stated next to each fixture. The printed values were not all compared one by
one; no disagreement was noticed.
