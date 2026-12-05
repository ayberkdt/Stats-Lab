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
| MR-01-01 | Operator protocol with shape, forward and transpose actions | `numerics.linalg.LinearOperator` (`matvec`, `rmatvec`); the repository names are kept, no second protocol. Re-checked: symbol present, `tests/test_linalg_operators_krylov.py` uses it, suite run green | verified |
| MR-01-02 | Dot-product (adjoint) identity check, scale-aware | `numerics.linalg.adjoint_test`; m11: `ExistingOperatorContractTest` (passes the right transpose, fails the wrong one with the exact inner products 3 and -1) | verified |
| MR-01-03 | Weighted adjoint `M_X^-1 A' M_Y` | `numerics.linalg.weighted_adjoint`; `tests/test_linalg_operators_krylov.py`; suite run green | verified |
| MR-01-04 | Derivative provider with value, gradient, JVP, VJP, HVP capabilities and a capability check | `numerics.ProductProvider` (ADR-0432) declares which of value, gradient, JVP, VJP and HVP exist and refuses the rest with a named reason (`capabilities`, `check`, `require`). `autodiff_provider` and `finite_difference_provider` build one; `test_derivative_capabilities.CapabilityTests`, `AutodiffFixtureTests`, `FiniteDifferenceTests`. `GradientProvider` is unchanged, and no existing route was moved to `ProductProvider` | verified |
| MR-01-05 | No silent method switch; exact-only refusal | `numerics.ApproximateGradientError`, `exact_only`; `tests/test_gradient_provider.py` (36 tests, green) | verified |
| MR-01-06 | Second-derivative method label (exact, approximated, unavailable) | `ProductProvider.second_derivative` (ADR-0432): a label is required with an HVP, it is declared by the caller and not guessed, and a finite-difference HVP cannot be `exact` (`test_derivative_capabilities.CapabilityTests.test_second_derivative_label_is_declared_not_guessed`, `LabelTests`, `FiniteDifferenceTests`) | verified |
| MR-01-07 | Evaluation cache with invalidation, counted calls apart from cache misses | `numerics.EvaluationContext` (ADR-0432): entries keyed on kind, point bytes and direction bytes under a key of model version, draw, fidelity, mesh, units and backend; a key change empties the cache, stale use raises, a non-finite result is not stored; lookups, hits, misses and actual calls are counted apart (`test_evaluation_cache.HitMissTests`, `InvalidationTests`, `FailureTests`, `ThreadTests`; provider-level use in `test_derivative_capabilities.CachedProviderTests`). The key does not see an input that changes without a key change. No existing route uses the context yet. The stale cache of `inverse.benchmarks.orbit.TwoBodyRangeModel` is fixed separately (see the findings) | verified |
| MR-01-08 | Solve result with status, counts, residuals, stop reason | `KrylovResult` has `status` and `stopped_by_callback` since ADR-0385, and `GMRESResult` adds cycle, step and product counts (ADR-0384). `KrylovResult` has the derived `relative_residual_norm` (the recomputed residual over the initial residual: `//b - A x// / //b//` for the zero start, `nan` when the initial residual is zero), `relative_normal_residual_norm`, `operator_products` (forward plus transpose applications) and `succeeded` (ADR-0454; `test_krylov_results.ScaledResultTests`: one CG step in closed form, the four solvers against exact `Fraction` residuals and normal residuals, a nonzero start, a zero right-hand side, an independent call counter). They are properties because a new field changes three frozen golden digests. `gmres` and `minres_qlp` were not edited, but their results inherit `KrylovResult` and therefore have the new properties; both keep their own counts, and for both `relative_normal_residual_norm` is `nan` (`gmres` records no normal residual and `minres_qlp` leaves its first entry `nan`; `test_krylov_results.InheritedResultTests`). The factor count of document 01 does not apply to a Krylov method; the preconditioner application count is on `PreconditionedKrylovResult`. Open: the other result classes keep their own fields | partial |
| MR-01-09 | Common status vocabulary | `core.solver_status` (ADR-0432): the fourteen statuses as constants, `is_success`, `is_certified`, `map_external_status` (an unlisted name maps to `unsupported`) and the read-only `audit_status_strings`. No existing result class was migrated to the constants. The full-tree audit lists 44 distinct literals outside the vocabulary (see the findings); `test_solver_status.VocabularyTests`, `MappingTests`, `ExistingResultStatusTests`, `AuditTests` | partial |
| MR-01-10 | Variable scaling and multiplier conversion (`x = S z`, `g_z`, `H_z`, `J_z`, constraint scaling) | m11: `numerics.VariableScaling`, `ConstraintScaling` (experimental, ADR-0393). Tests that call the module: exact values of MI-04 (`ScalingMapTest`), bit-for-bit Hessian symmetry, overflow-order cases, the callback forms, the Jacobian and VJP checks against forward and reverse mode, and an exact scaled KKT solve whose data come from MI-18. The Taylor-scan, forward-mode gradient and reverse-over-forward tests check the oracle values `gradient_z` and `hessian_z` against AD, not the module | verified |
| MR-01-11 | Optional-backend lazy import and dtype rule | NumPy backend lazy. `numerics.linalg.krylov` declares binary64 in its module text ("Numeric scope") and tests the rule (ADR-0440; `test_krylov_audit.DtypeRuleTests`): integers, `Fraction` and NumPy real arrays convert entrywise, text and complex entries raise `TypeError` in the seven solvers that share the input helper (`conjugate_gradient`, `cgls`, `lsqr`, `lsmr`, `gmres`, `minres`, `minres_qlp`). The rule is extended to the operator layer and declared in the module text of `operators` (ADR-0454; `test_krylov_results.OperatorDtypeRuleTests`): `_vector` refuses complex numbers (NumPy complex arrays and scalars included) with `TypeError`, and `DenseOperator`, `DiagonalOperator` and `Convolution1DOperator` refuse text and convert `int`, `bool`, `Fraction` and real NumPy arrays exactly. Open: an operator application (`matvec`, `rmatvec`, a callback output) still converts numeric text such as `"1.5"`, because the frozen reference tests pin it (`test_hot_path_equivalence_wave5.CountingOperatorTests`); the solvers refuse text before any application (ADR-0440); no other module of the package declares the rule | partial |
| MR-01-12 | Stability registry for new APIs | Every module of the first wave is registered `experimental` in `core.stability` (`numerics.linalg.sparse`, `numerics.linalg.gmres`, `numerics.linalg.kkt`, `numerics.optimize.convex.equality_qp`, `numerics.optimize.unconstrained.lbfgs`, `numerics.optimize.unconstrained.box_projected`, `numerics.optimize.operator_least_squares`, `numerics.optimize.manifold.embedded`, `numerics.optimize.manifold.first_order`, `numerics.optimize.stochastic.sgd`, `numerics.optimize.stochastic.sample_average`, `engineering.risk.measures.cvar_optimization`, `engineering.risk.measures.dro`, `engineering.reliability.robust`, `numerics.implicit.scaling`), and so is every new module of the second wave (`numerics.optimize.convex.inequality_qp`, `numerics.optimize.constrained.nlp`, `numerics.optimize.constrained.interior_point`, `numerics.implicit.kkt`, `inverse.adjoint.reduced`, `inverse.gaussian.goal_oriented`, `numerics.optimize.manifold.spd`, `numerics.optimize.riemannian_trust_region`, `numerics.linalg.incomplete_factorization`, `numerics.linalg.sparse_factorization`), and so is every new module of the third wave (`numerics.optimize.constrained.sqp`, `numerics.implicit.nlp_adapter`, `numerics.linalg.minres_qlp`, `numerics.linalg.sparse_lu`, `core.solver_status`, `numerics.autodiff.cache`, `numerics.autodiff.capabilities`, `numerics.optimize.stochastic.variance_reduced`, `numerics.linalg.covariance_preconditioner`, `numerics.optimize.constrained.interior_point_sparse`), and so is every new module of the fourth wave (`engineering.risk.measures.wasserstein_dro`, `numerics.optimize.riemannian_lbfgs`, `inverse.adjoint.adaptive`, `inverse.gaussian.laplace`, `numerics.optimize.constrained.filter_line_search`, `numerics.linalg.amg`, `core.campaign_report`, `core.resource_records`; `numerics.optimize.manifold.embedded` keeps its label); `numerics.linalg.krylov` still inherits package-level stable (ADR-0440, tested) | partial |
| MR-01-13 | Test helper: adjoint dot-product probe | m11: `tests/linalg_helpers.py` `adjoint_probe`, with a wrong-transpose negative control | verified |
| MR-01-14 | Test helper: Taylor remainder scan, first and second order, HVP gradient remainder | m11: `tests/linalg_helpers.py` `taylor_scan`, `hessian_vector_scan`; slopes 1, 2, 3 on a non-polynomial function, exact-zero detection, wrong-gradient control. `inverse.check_derivatives` also exists | verified |
| MR-01-15 | Test helper: operator-call counters | `numerics.linalg.CountingOperator`; m11 `counted`, `assert_call_budget` | verified |
| MR-01-16 | Test helper: forbidden dense materialization | m11: `tests/linalg_helpers.py` `no_dense_guard` (patches the name `materialize` in `uncertis` modules, restores it also in modules first imported inside the block); matrix-free LSQR runs under it. Scope: only calls of `materialize` are seen; a dense matrix built through `matvec` or `to_dense` is not, and an aliased import is not patched | partial |
| MR-01-17 | Test helper: seeded exact fixture generator independent of the library | m11: `tests/math_infra_oracles.py` (standard library only; syntax-tree check and clean-interpreter test), `seeded_integer_matrix`, `seeded_integer_vector` | verified |
| MR-01-18 | NaN and wrong-length callback output rejected | `tests/test_linalg_operators_krylov.py`; m11: `NanNeverSucceedsTest` (CG, MINRES, LSQR and `adjoint_test` never report success on a NaN or infinite callback; all raised `ValueError` when run). NaN-returning objectives in the derivative routes are not refused (not covered) | verified |
| MR-01-19 | Fixtures MI-01 to MI-05 | See the fixture table | verified |
| MR-02-01 | COO builder with index validation, duplicate summation, explicit zeros | `numerics.linalg.COOBuilder`, `from_triplets`: validation at insertion, stable counting sort, duplicates summed in input order, explicit-zero policy, nonfinite refusal; `test_linalg_sparse.Mi06FixtureTests`. Index width: Python integers, memory only (module docstring) | verified |
| MR-02-02 | CSR immutable storage | `numerics.linalg.CSRMatrix`: immutable, invariants checked, the first violated invariant named; `Mi06FixtureTests.test_mi_06_malformed_arrays_are_refused`, `ImmutabilityAndConversionTests` | verified |
| MR-02-03 | CSC storage and O(nnz) transpose | `numerics.linalg.CSCMatrix`; transpose by counting in `O(nnz + m + n)` (`Mi06FixtureTests.test_mi_06_transpose_twice_is_the_identity`). The complexity is by construction (EQ-LINALG-SPARSE-002); no timing fit was made | verified |
| MR-02-04 | Sparse matvec and transpose action without dense fallback | `matvec` and `rmatvec` of both formats, accepted by `conjugate_gradient`, `minres`, `lsqr` and `lsmr`, with `materialize` patched to fail (`OperatorProtocolTests`, `test_solvers_never_materialize_a_sparse_matrix`) | verified |
| MR-02-05 | Sparse diagonal, symmetry report, submatrix, block assembly, diagonal shift | `diagonal`, row and column norms, `scale`, `shift_diagonal`, `symmetry_report`, `submatrix` (`OperationTests`). Block assembly goes through the existing stack operators: `VStackOperator` and `BlockDiagonalOperator` are tested with CSR input, and `HStackOperator` and `ComposedOperator` (two and three factors, also nested with `VStackOperator`) with CSR, CSC and mixed blocks, forward and transpose against exact `Fraction` products, with the refusal of mismatched shapes (ADR-0455; `test_sparse_blocks_preconditioners.SparseBlockOperatorTests`) | verified |
| MR-02-06 | Sparse factorization with solve, transposed solve | `numerics.linalg.sparse_cholesky` (symmetric positive definite, with `solve` and `solve_many`, an ordering, fill and flop counts, refusal of a pivot that is not positive) and `numerics.linalg.sparse_factorization.sparse_ldl_quasidefinite` (quasi-definite, inertia) (ADR-0427); `numerics.linalg.sparse_lu_factor` (nonsymmetric `P A Q = L U` with `solve`, `solve_transpose`, `solve_many`, threshold pivoting and a refusal that names the failing column) (ADR-0431); `test_sparse_factorization.ExactCholeskyTests`, `SymbolicTests`, `RefusalTests`, `QuasiDefiniteTests`, `test_sparse_lu.SpecificationExampleTests`, `ExactFactorsTests`, `RefusalTests`. Not covered: supernodal or multifrontal methods, numerical pivoting inside the symmetric factorizations | verified |
| MR-02-07 | Optional SciPy interoperability | `numerics.linalg.to_scipy_csr` (always copies; float64, int32 or int64 indices, sorted, explicit zeros kept), `from_scipy_sparse` (no mutation, duplicates summed in `tocoo()` order, dtype policy, refusal of complex and non-finite data) and `scipy_splu_solve` (a comparator) (ADR-0431); the lazy import is checked in a fresh interpreter and with the import mocked to fail (`test_sparse_lu.ImportPathTests`, `ScipyInteroperabilityTests`, skipped with a reason when SciPy is absent). Scope: a comparator, never an oracle. Not covered: SciPy `LinearOperator` wrappers, `spilu`, any claim about SciPy's fill or permutation | verified |
| MR-02-08 | Symbolic versus numeric factor reuse | `numerics.linalg.symbolic_cholesky` returns a `SymbolicFactorization` (the pattern is computed before any value) and `sparse_cholesky(matrix, symbolic=...)` reuses it and refuses a different pattern (`test_sparse_factorization.SymbolicTests.test_symbolic_reuse_for_new_values_and_refusal_for_new_pattern`); symmetric factorizations only, and no backend library, so no statement about SciPy | verified |
| MR-02-09 | Matrix-free kept distinct from sparse; dense conversion only with an explicit limit | Sparse matrices keep entries you can read and are separate from matrix-free operators; `to_dense` needs an explicit `max_entries` (`test_to_dense_needs_an_explicit_limit`) | verified |
| MR-02-10 | Fixture MI-06 | `MI-06` passes; see the fixture table | verified |
| MR-02-11 | 1D Poisson tridiagonal, eigenvalues `2 - 2 cos(j pi/(n+1))` | `numerics.linalg.sparse_poisson_1d`: `nnz = 3n - 2`, eigenpairs `2 - 2 cos(j pi/(n+1))`, n = 10, 1000 and 100000 (`PoissonFixtureTests`; the matrix-free oracle is a stencil written in the test) | verified |
| MR-02-12 | 2D five-point Laplacian by Kronecker sum | `numerics.linalg.sparse_poisson_2d` by Kronecker sum: stencil equality on four grids and `nnz` at 32^2, 128^2 and 256^2; sine modes are checked at 32^2, and at 128^2 and 256^2 (ADR-0455; `test_sparse_blocks_preconditioners.PoissonModeTests`): the modes `sin(i k pi/(nx+1)) sin(j l pi/(ny+1))` with the eigenvalue `4 - 2 cos(k pi/(nx+1)) - 2 cos(l pi/(ny+1))` for `(1, 1)`, `(n, n)`, `(1, n)`, `(n, 1)` and interior pairs, a rectangular 24 x 40 grid for the numbering `ix + nx iy`, with a tolerance of `8 * 64 * 2^-52` and negative controls. The function has no grid scale | verified |
| MR-02-13 | 1D bar stiffness assembly and free-free null space | `numerics.linalg.assemble_bar_stiffness`: first node eliminated, element order and node numbering do not matter, a free-free bar reports its rigid modes and is not shifted (`BarStiffnessTests`) | verified |
| MR-02-14 | Nonsymmetric sparse factorization residual for A and A' | `numerics.linalg.sparse_lu_factor` (ADR-0431): residuals of `A x = b` and `A' y = c` at `n = 10^4` for a convection-diffusion tridiagonal matrix and for a row-exchanged one that pivots off the diagonal, asserted below `1e-13` (tridiagonal) and `2e-13` (row-exchanged) in the maximum norm under the dense-materialization guard with `to_dense` patched to fail; several right sides and exact `Fraction` solutions on small cases (`test_sparse_lu.ConvectionDiffusionTests`, `GrowthAndSolveTests`, `ExactFactorsTests`) | verified |
| MR-02-15 | Memory and performance gates at n = 10^4 and 10^5 | Structural size and traced allocation are measured at n = 10^4 (`test_traced_peak_memory_at_ten_thousand`, `test_no_dense_guard_at_ten_thousand`); the n = 10^5 cases run in the slow tier only. The sparse Cholesky of the 100 x 100 grid (`n = 10^4`) runs under the dense-materialization guard with `to_dense` patched to fail, `nnz(L)` is bounded by `25 n` for minimum degree, and fill and flops of three orderings are reported (ADR-0427). No RSS, no stored timing logs and no comparison with SciPy or a matrix-free operator; no timing claim is made beyond the measurements recorded in ADR-0427. The nonsymmetric LU of `n = 10^4` also runs under the guard (ADR-0431, one run, `A'A` and `A + A'` orderings); the `n = 10^5` case is in the slow tier, not run | partial |
| MR-03-01 | Preconditioned CG (SPD) | `numerics.linalg.conjugate_gradient(preconditioner=...)`; `tests/test_preconditioned_solves.py` (43 tests, green); m11: MI-07 against exact fractions | verified |
| MR-03-02 | CG breakdown on an indefinite operator (`p'Ap <= 0`) | `conjugate_gradient` stops with `breakdown` when `p'Ap <= 0` and with `preconditioner_breakdown` when `r'Pr <= 0`; audit only, no source change (ADR-0385). The test is exactly `<= 0`, so a tiny positive curvature from rounding is accepted. `test_linalg_minres_preconditioned.ConjugateGradientAuditTests` | verified |
| MR-03-03 | MINRES, unpreconditioned | `numerics.linalg.minres`; `tests/test_preconditioned_solves.py`; m11: MI-08 | verified |
| MR-03-04 | MINRES with a preconditioner | `numerics.linalg.minres(..., preconditioner=P)` in the `P`-inner product; success only on the true Euclidean residual (ADR-0385). `test_linalg_minres_preconditioned.PreconditionedMinresTests`; the unpreconditioned path is bit-identical to a frozen copy of the base (`UnpreconditionedBitIdentityTests`) | verified |
| MR-03-05 | Restarted GMRES | `numerics.linalg.gmres` (ADR-0384): Arnoldi with modified Gram-Schmidt, Givens rotations, right preconditioning, true residual recomputed at every restart; `test_linalg_gmres` (exact rational routes and counting tests) | verified |
| MR-03-06 | FGMRES | `numerics.linalg.gmres(..., flexible=True)`: a varying preconditioner converges, the ordinary form does not, and flexible equals ordinary for a fixed `P` (`test_linalg_gmres.FlexibleTests`) | verified |
| MR-03-07 | LSQR | `numerics.linalg.lsqr`; `tests/test_linalg_operators_krylov.py`; m11: MI-10 plain, damped, rank-deficient | verified |
| MR-03-08 | LSMR | `numerics.linalg.lsmr`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-09 | CGLS | `numerics.linalg.cgls`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-10 | Lanczos with full reorthogonalization | `numerics.linalg.lanczos_eigenpairs` (ADR-0440): basis defect `2e-16` with full reorthogonalization and `0.84` without on a Strakos diagonal, ghost Ritz values without it, the path-Laplacian spectrum `2 - 2 cos(k pi/(n+1))`, an exact invariant subspace ending in `breakdown` without a division by zero, and operator scales outside `[1e-100, 1e100]` (`test_krylov_audit.LanczosAuditTests`); the mutant with the reorthogonalization passes removed is killed. `breakdown` flags only an invariant subspace met before the last requested step (open: at the last step `residual_norms` near zero is the signal) | verified |
| MR-03-11 | Power iteration, Hutchinson trace, randomized SVD | `numerics.linalg.power_iteration`, `hutchinson_trace`, `randomized_svd` (ADR-0440): `HutchinsonAuditTests` (the probes are Rademacher within a five-standard-error band and the estimate equals the exact mean of the recorded probes; a separate test checks the identity the estimator rests on by enumeration for `n <= 10` and does not call the library), `RandomizedSvdAuditTests` (known gap, zero and low rank, operator scale), `PowerIterationAuditTests` (the estimate is a lower bound; `converged` means the estimate stopped changing, not that it is accurate, and is pinned as such; the run underflows below an operator scale of about `1e-154`). `hutchinson_trace` overflows at operator scale near `1e155` (open). The older `tests/test_hot_path_equivalence_wave5.py` and `tests/test_deflated_trace.py` pass unchanged | verified |
| MR-03-12 | Singular symmetric systems (MINRES-QLP) | `numerics.linalg.minres_qlp` (ADR-0430; Algorithm 1 of the arXiv preprint, deviations listed in the ADR): the minimum-length solution of compatible systems and the minimum-length least-squares solution of incompatible ones against exact `Fraction` pseudo-inverse oracles (`test_minres_qlp.DiagonalFixtureTests`, `NeumannFixtureTests`, `HadamardSpectrumTests`); the contrast with plain `minres` (`NeumannFixtureTests.test_plain_minres_is_not_minimum_length_when_incompatible`, `DiagonalFixtureTests.test_plain_minres_contrast_on_diagonal_incompatible`); a preconditioner (`PreconditionerTests`); status and refusals (`StatusAndRefusalTests`). Not covered: a shift, a start vector, the true MINRES-to-QLP transfer, complex Hermitian systems, reorthogonalization of the Lanczos process (a few percent of mildly incompatible systems end `true_residual_check` with a correct iterate), and a tolerance looser than the default (see the findings) | partial |
| MR-03-13 | True residual recomputed at the end and counted | `KrylovResult.true_residual_norm`; `tests/test_linalg_operators_krylov.py` (suite run green) | verified |
| MR-03-14 | Stopping on the true residual, not the recursive residual | `gmres` and the preconditioned `minres` declare success only on the recomputed true residual (`test_linalg_gmres.CountingTests`, `PreconditionedMinresTests.test_converged_implies_true_euclidean_residual`). `conjugate_gradient`, `cgls`, `lsqr` and `lsmr` keep a `residual_tolerance` stop only when the recomputed residual is within ten times the threshold or a rounding floor, otherwise `true_residual_check` (ADR-0440; `test_krylov_audit.TrueResidualGateTests`, including a float32 operator and a drifted recursive residual; the mutant with the gate disabled is killed). The default `normal_tolerance` stops of `cgls`, `lsqr` and `lsmr` stay recursive by decision (ADR-0454): a recomputation adds two products and the reference counts are frozen, so the verified stop is the opt-in `verify_normal_residual=True`. Constructed cases where the default stop is not a true stop, with the recomputed value (`test_krylov_results.NormalStopTests`): a float32 operator (`cgls`, a true normal residual far above ten times the threshold) and a damped nonzero start (`lsqr`, `lsmr`: the normal residual is `damping^2 //x_0//`, derived in the test). Defect fixed: the opt-in check had no rounding floor and refused a true stop with a zero threshold (regression test with a recorded 3 x 2 system and an exact `Fraction` normal residual below 1e-14). `condition_limit` still reports `converged=True` with `status` `singular`, because the frozen golden digest of `lsqr(..., condition_limit=2.0)` contains it; `succeeded` is the flag that maps it to `False` (if that digest is ever regenerated, `converged` should become `False` there, by the rule of document 01 that a failed state never maps to success) | partial |
| MR-03-15 | Normwise backward error for Krylov results | `numerics.linalg.normwise_backward_error` with `BackwardErrorEstimate` (`BackwardErrorTests`), and `numerics.linalg.attach_backward_error` (ADR-0438), which returns a Krylov result unchanged with the error of its solution on the original system (`least_squares_caveat` flags `cgls`, `lsqr`, `lsmr`, damped and non-square cases; `test_covariance_preconditioner.BackwardErrorTests`). The solvers themselves still do not report it, and an error with an estimated norm is not certified | verified |
| MR-03-16 | Labelled operator-norm estimate | `BackwardErrorEstimate.operator_norm_source` labels the norm `given` or estimated (`BackwardErrorTests.test_estimated_norm_is_labelled_and_leans_high`) | verified |
| MR-03-17 | Zero-denominator handling | A zero denominator with a nonzero residual gives `inf`, not zero (`BackwardErrorTests.test_zero_denominator_with_nonzero_residual_is_not_zero`); `gmres` handles `b = 0` as `zero_rhs`. ADR-0440 closes the own-arithmetic part for `conjugate_gradient`, `cgls`, `lsqr` and `lsmr`: a `ZeroDivisionError` or `OverflowError` of the recurrence ends with `breakdown` (`ValueError` with `raise_on_breakdown=True`), the same errors from a callback, operator or preconditioner propagate, and `cgls` no longer reports `exact` for an underflowed `A'r_0` (`test_krylov_audit.ZeroDenominatorTests`, `ReviewFixTests`). Open: a non-finite value inside a dot product or an operator input at extreme scales still raises `ValueError`; an operator scale far from one is unsupported (`cgls` breaks down beyond about `1e-30` to `1e30`, and the `lsmr` condition estimate is not scale-free); a C callback without a Python frame cannot be told from the solver's own arithmetic | partial |
| MR-03-18 | Preconditioner action is `M^-1 r` | `numerics.linalg.preconditioners` module text and `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-19 | Jacobi preconditioner with refusal of non-positive diagonal | `numerics.linalg.JacobiPreconditioner`; refusal stated in the module text; `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-20 | Block Jacobi with per-block Cholesky and setup cost count | `numerics.linalg.block_jacobi_preconditioner`; `tests/test_preconditioned_solves.py` (green) | verified |
| MR-03-21 | Preconditioner declaration (SPD, fixed), identity and counters | `numerics.linalg.incomplete_factorization`: `declared_property` (`"spd"` or `"general"`), `applications`, `transpose_applications` and `setup_cost` on ILU(0), IC(0) and SSOR (`test_incomplete_factorization.Ilu0Tests.test_declared_general_and_counted`, `SolverIntegrationTests`, `DeclaredPropertyTests`); the same record on the AMG preconditioner (`AMGPreconditioner`, `AMGSetupCost`; `test_amg.ConventionTests`). Jacobi, block Jacobi and the new `IdentityPreconditioner` carry `declared_property`, `applications`, `transpose_applications` and `setup_cost` with the same conventions (ADR-0455; `test_sparse_blocks_preconditioners.PreconditionerCounterTests`), counted by `conjugate_gradient`, `minres`, `minres_qlp`, `gmres`, `preconditioned_cg`, `preconditioned_minres` and `preconditioned_gmres`; for all three preconditioners with `conjugate_gradient`, `minres`, `minres_qlp` and `gmres`, the solution, iteration count and stop reason equal those of an uncounted operator (`test_counting_changes_nothing`). The counter of `minres`, `minres_qlp` and `preconditioned_minres` includes the two applications of the symmetry probe (when `symmetry_tolerance` is not `None` and `n > 1`), which `result.preconditioner_applications` does not. How "fixed" is met: the three preconditioners of this package are stationary linear operators (a diagonal scaling, a blockwise Cholesky solve and the identity), so each application is the same linear map; the Krylov solvers of `numerics.linalg` have a flexible variant only in `gmres(flexible=True)` | verified |
| MR-03-22 | Identity, SSOR, incomplete factorizations, AMG adapters | SSOR, ILU(0) and IC(0) are implemented and tested against exact rational constructions (ADR-0426); the identity is `IdentityOperator`, and as a preconditioner with counters `IdentityPreconditioner` (`identity_preconditioner(size)`, ADR-0455; row MR-03-21). `numerics.linalg.smoothed_aggregation_amg` (ADR-0446) is a symmetric V-cycle with smoothed aggregation for scalar SPD problems (the constant vector as near-null space): symmetry and positivity of the cycle against exact `L D L'` pivots, the two-level case by hand, the prolongator on the constant vector, the structural SPD identity, the drop bound, the filtered-diagonal fallback, a visible stall, and iteration counts against Jacobi (`test_amg`). Not covered: near-null-space vectors other than the constant, block problems, W- and F-cycles, nonsymmetric and indefinite matrices; the source paper was not read, and no time speedup is claimed (pure Python) | verified |
| MR-03-23 | Preconditioner from covariance objects | `numerics.linalg.prior_preconditioner` (left form `P = C`), `split_prior_preconditioning`, `prior_preconditioned_misfit` and `solve_prior_preconditioned` (ADR-0438): `SplitFormTests` (with a full dense-Cholesky check), `CgStepBoundTests` (exact arithmetic: `n = 5`, rank 2, exactly 3 `Fraction` CG steps, more for the plain Hessian; both forms about rank plus one steps at `n = 40`), `RefusalTests` (a positive semidefinite prior is refused). Not covered: precision-only priors, low-rank prior updates, nonlinear forward models | verified |
| MR-03-24 | Fixtures MI-07 to MI-11 | All five pass (MI-11 since ADR-0426); see the fixture table | verified |
| MR-03-25 | ILU(0): defining property, exact LU on a tridiagonal matrix, transpose solve, refusals | `numerics.linalg.ilu0`; `test_incomplete_factorization.Ilu0Tests`, `TransposeContractTests` | verified |
| MR-03-26 | IC(0): exact Cholesky on a tridiagonal matrix, reported shift policy, refusal with `shift="none"` | `numerics.linalg.ic0`; `test_incomplete_factorization.Ic0Tests` (Kershaw-type matrix: pivot -5 against the exact pivots 3, 5/3, 3/5, 1/3) | verified |
| MR-03-27 | SSOR with `0 < w < 2`, transpose solve, declared property | `numerics.linalg.ssor`; `test_incomplete_factorization.SsorTests` (dense `M` in `Fraction`) | verified |
| MR-03-28 | CG and MINRES refuse a preconditioner that is not declared SPD | `numerics.linalg.preconditioned_cg`, `preconditioned_minres`; `test_incomplete_factorization.SolverIntegrationTests.test_cg_and_minres_refuse_a_general_preconditioner` | verified |
| MR-03-29 | Measured study of GMRES, CG and MINRES over preconditioners | `numerics.linalg.preconditioner_study`; `test_incomplete_factorization.StudyTests`, `StudyShiftTests` (operation counts, residuals recomputed from `A`, the IC(0) shift column; one pair of 12 x 12 matrices; no claim of general speedup) | partial |
| MR-04-01 | Matrix-free smooth minimization: limited-memory BFGS two-loop | `numerics.optimize.minimize_lbfgs`, `two_loop_direction` (ADR-0387): memory cap, curvature skip or damping, strong-Wolfe search of `minimize_bfgs`, evaluation budget; `test_lbfgs_box.TwoLoopTests`, `CurvatureSafeguardTests`, `SafeguardEndToEndTests` | verified |
| MR-04-02 | Projected gradient and box active set | `numerics.optimize.minimize_box_projected`, `projected_gradient_residual`, `box_kkt_report` (ADR-0387): active/free partition, projected Cauchy step, KKT signs and signed multipliers; labelled not L-BFGS-B; `BoxSolverTests`, `ProjectedResidualTests` | verified |
| MR-04-03 | Levenberg-Marquardt on operators (JVP and VJP) | `numerics.optimize.operator_least_squares`, `derivative_product_callbacks`, `jacobian_operator` (ADR-0388): damped steps by LSQR or LSMR on `J D^-1`, gain-ratio updates, attempt history, separate counts; `test_operator_least_squares` (the dense `least_squares` stays the reference). Not done: bounds, robust losses, a preconditioner for the inner solve | verified |
| MR-04-04 | Trust-region audit (Steihaug) | Audit of `trust_region_newton_cg` and `steihaug_cg` against MI-14 (ADR-0388): the fixture holds with no source change; one defect found in `trust_region._boundary_tau` (overflow) and fixed, see the findings table. `test_operator_least_squares.TestMI14TrustRegionAudit`, `TestTrustRegionBoundaryOverflow` | verified |
| MR-04-05 | Acceptance cases MI-12 to MI-17 | MI-12 to MI-16 pass; MI-17 is `partial`; see the fixture table | partial |
| MR-05-01 | KKT block assembly and sign convention | `numerics.linalg.SaddlePointOperator`, `numerics.optimize.kkt_residual`, sign convention `L = f + lambda'(A x - b)` with `lambda = -4` for the MI-18 data (`test_kkt_equality_qp.EqualityQPTests.test_mi18_wrong_sign_is_detected`, `SaddleOperatorTests`) | verified |
| MR-05-02 | Schur complement and null-space solves for equality QP | `numerics.optimize.solve_equality_qp` with the `kkt`, `schur` and `nullspace` routes, `numerics.linalg.SchurComplementOperator`; 60 random problems against exact KKT solves (`EqualityQPTests`, `SaddleOperatorTests`) | verified |
| MR-05-03 | Inequality QP, active set | `numerics.optimize.solve_convex_qp` (ADR-0420): primal active set with a phase I, release of the most negative multiplier, deterministic ties, row scaling with the multipliers mapped back, exact Farkas and recession certificates (`infeasible_certified`, `unbounded_certified`; `suspected_infeasible` when the exact check fails), KKT records in scaled and unscaled form, a dual bound under a stated condition, nonunique solutions reported; checked against exact enumeration of the active subsets (`test_qp_active_set.RandomAgainstEnumerationTests`, `InfeasibleTests`, `UnboundedTests`, `DegenerateTests`, `ScalingTests`, `NonuniqueTests`). Small dense convex problems only. Not covered: a finiteness proof of the anti-cycling rule (Bland's rule is a result for the simplex method), warm starts, sparse data, nonconvex `H`, a SciPy or HiGHS comparison | partial |
| MR-05-04 | Infeasibility certificate for equalities | `numerics.linalg.analyze_equality_constraints`: rank, redundant consistent rows and a checked certificate `A'y = 0`, `b'y != 0`; complete pivoting on small dense problems, not QR or SVD (`ConstraintAnalysisTests`, MI-20) | verified |
| MR-05-05 | Saddle-point solvers on sparse systems | `numerics.linalg.solve_saddle_point_minres`: matrix-free MINRES with a block-diagonal split preconditioner, accepted by the unscaled residual (`SaddleMinresTests`, MI-22 on a chain system, not a Stokes discretization). A sparse direct LDL' of quasi-definite KKT matrices with a static ordering exists (`numerics.linalg.sparse_ldl_quasidefinite`; the MI-22 chain with a dual block `-I/2` at 3 and 2000 blocks, `test_sparse_factorization.QuasiDefiniteTests`). The zero dual block of MI-22 itself is not quasi-definite and is refused by that LDL', not factored | partial |
| MR-05-06 | Fixtures MI-18 to MI-22 | All five pass (MI-19 since ADR-0420); see the fixture table | verified |
| MR-06-01 | SQP | `numerics.optimize.minimize_sqp` (ADR-0428): damped BFGS or convexified exact Hessian, l1 merit function with an adaptive penalty, an elastic subproblem, a second-order correction, termination on the KKT residual. Verified for the tested class: small dense problems, the fixtures MI-23 to MI-30, 20 exactly enumerated convex QPs and seeded nonconvex starts (`test_sqp.FixtureTests`, `IndependentSolverTests`, `ElasticAndShiftTests`, `MaratosTests`, `QuasiNewtonTests`, `FailureSemanticsTests`, `ReviewFixTests`). Not covered: a trust region or a filter, restoration beyond the elastic subproblem, sparse or matrix-free subproblems, a SciPy SLSQP or IPOPT comparison, row-norm scaling inside the solve, any global or second-order claim, a convergence theory for the combination as coded | verified |
| MR-06-02 | Primal-dual interior point | `numerics.optimize.minimize_interior_point` (ADR-0421): slack form, inertia check with recorded shifts, fraction to the boundary, convergence decided on the original KKT residual. Verified for the tested class: small dense problems with exact Hessians, the convex fixtures MI-23 to MI-27, two nonconvex ones, 20 random convex QPs against exact enumeration (`test_interior_point.FixtureTests`, `QuadraticProgramEnumerationTests`, `ReviewFixTests`). Not covered by the dense method: matrix-free and sparse solves (they are `numerics.optimize.minimize_interior_point_sparse` of ADR-0439, `partial`: no scaling, no derivative check, no Farkas certificate, no diagnostics, no symbolic reuse for the LDL route, no `n = 10^5`; the matrix-free route stagnates on general rows beyond small sizes), adaptive barrier updates | verified |
| MR-06-03 | Merit function, line search, restoration, infeasibility handling | l1 merit with an Armijo model, and rejection of trials outside the domain (`test_interior_point.FailureSemanticsTests`, MI-29); a certificate for affine rows verified in exact rational arithmetic (`infeasible_certified`; a vector that passes only compensated sums, or a nonlinear system, gives `suspected_infeasible`; MI-27). `minimize_interior_point(globalization="filter")` (ADR-0445) adds a filter line search (explicit margins, `f` and `h` steps, a minimal step length) and a feasibility restoration phase; it was written from the rules of EQ-OPT-FILTER-001 and EQ-OPT-FILTER-002, not from a source that was read, and no convergence theorem is claimed. `suspected_infeasible` now needs a violation that is stationary at a positive value and that no probed direction decreases at the stationary point (`test_filter_line_search.FailureLabelTests`, `EvidencePointTests`). `minimize_sqp` (ADR-0428) adds an elastic subproblem and a second-order correction, and has no filter. `minimize_interior_point(second_order_correction=True)` (ADR-0461, merit route) follows a rejected first trial by one corrected step from the same factorization with the residual `alpha r + r_trial` of the slack form. Maratos problem `min 2 (x^2 + y^2 - 1) - x` on `x^2 + y^2 = 1`: from `(cos t, sin t)` with the exact multiplier the full step has `c = sin^2 t` and `f` up by `sin^2 t` (checked at the recorded trial point), and the corrected point equals `x + p - (sin^2 t / 2) x`; the accepted steps are 6, 6, 8 (5, 5, 7 rejected) without the correction and 2, 3, 4 (1 rejected per corrected step: the first trial, replaced by the corrected point) with it for `t = 0.1, 0.3, 0.8`, and 7 and 9 accepted (4 and 7 rejected) against 5 and 6 accepted (2 and 2 rejected) for the inequality form at `t = 0.3, 0.8` (`test_interior_point_scaling_soc.MaratosTests`, `CorrectedStepEquationTests`). Open: no convergence theorem and one correction per iteration (the formulas are derived in the ADR from the classical rule; the sources were not read); the correction is not available with the filter route or the sparse routes; no restoration with its own barrier problem or proximal term, no restoration on the slacks, the sparse and matrix-free routes have no filter | partial |
| MR-06-04 | Constraint scaling inside the solvers | `minimize_interior_point(constraint_scaling="row_norm")` with the `numerics.ConstraintScaling` map back, scaled and unscaled residuals with the divisors from the scaled multipliers, and an objective scale inside the solve (`test_interior_point.ScalingTests`, `FixtureTests.test_tiny_row_needs_scaling`). `minimize_interior_point(variable_scaling=VariableScaling(S))` (ADR-0461) runs the iteration in `z = S^-1 x` (objective, rows, Jacobians, products, Hessians and bounds mapped; `S` replaces `variable_scale` in the scaled residuals) and maps the point, the constraint multipliers (unchanged), the bound multipliers (divided by `s_j`), the slacks, the row scales and the residual back; `result.kkt` is the residual of the original problem with `S` as its variable scale (so `kkt.max_scaled` is not comparable with an unscaled run of a problem that has its own scale), `result.variable_scaling` holds `z`, the scaled and the original residual, a scaled `converged` becomes `stagnation` when the original residual cannot be evaluated, and a Farkas vector is checked again on the original rows (`test_interior_point_scaling_soc.BoxScalingTests`, `ConstraintScalingTests`). Box problem with the exact corner solution and exact bound multipliers: without a problem scale the default needs 47 accepted and 103 rejected steps (a = 1e6, b = 1e-6) and the scaled run 6 and 0, both at the exact solution. The method is nearly affine invariant (the same problem with `variable_scale = S` also needs 6 steps), so the gain is limited to bounds, slacks and shifts that meet the absolute thresholds. Open: row and variable scaling inside `minimize_sqp` (MR-06-01), the sparse and matrix-free interior-point routes (MR-06-02), and the filter route, which refuses the option | partial |
| MR-06-05 | Fixtures MI-23 to MI-30 | All eight pass; for MI-28 and MI-30 the diagnostics are tested and no derivative is offered (`derivative_claim == "none"`), so there is no derivative refusal to test. The filter route reproduces MI-23 to MI-30 (`test_filter_line_search.SameFixturesTests`) | verified |
| MR-07-01 | Implicit tangent, residual form | `numerics.residual_implicit_tangent`; `tests/test_implicit_derivatives.py` (green); m11 oracle MI-36 | verified |
| MR-07-02 | Implicit adjoint, residual form | `numerics.residual_implicit_adjoint`; `tests/test_implicit_derivatives.py` (green) | verified |
| MR-07-03 | Linear tangent and adjoint | `tests/test_implicit_derivatives.py` (green) | verified |
| MR-07-04 | Implicit certificate fields for KKT systems | `numerics.SolutionDerivativeCertificate` (ADR-0422): KKT residual components, active and weakly active sets, scaled margins, inertia with its reliability flag, a second-order flag, a condition estimate labelled a lower bound, independent tangent and adjoint residuals, factorization and solve counts, regularization 0, assumptions (`test_solution_derivatives.RecordChecksTests`, `ConditionEstimateTests`, `MI31RidgeTests.test_mi_31_certificate_fields`). An operator route (`numerics.operator_kkt_solution_map`, ADR-0449): MINRES on a matrix-free KKT operator, acceptance by a blockwise backward-error test, a Lanczos lower bound of the condition number and a witness of singularity, both labelled estimates; the certificate has `nonsingularity` (`"not established"` or `"witness of singularity"`, never established), `rank_upper_bound` `None` without a witness, `probe_steps_run`, and `second_order_sufficient=None` (`test_solution_derivatives_operator.OperatorParityTests`, `OperatorLargeSystemTests` with order 10^4 under the no-dense guard, `OperatorDependentRowsTests`, `OperatorProbeDepthTests`). It gives no inertia and cannot prove nonsingularity, and the default probe depth misses a duplicated active row at order 332 | partial |
| MR-07-05 | Adapter from a nonlinear-program result to a residual map | `numerics.nlp_solution_map` (ADR-0429): builds the map from a `ParametricNLP` and an `NLPResult` and refuses an unconverged status, a recomputed KKT residual above a threshold, a negative multiplier, a weakly active or unresolved row, non-finite values, a missing exact Hessian and a second-order or singular refusal of the map (`test_nlp_solution_adapter.GateTests`, `FixtureTests`, `ReviewFixTests`). Verified for the dense small path. Not covered: a parameter in the bounds, an operator route | verified |
| MR-07-06 | Finite-difference re-solve validation helper | `numerics.finite_difference_study` (step grid 1e-1 to 1e-7 scaled to `theta`, plateau, one-sided gap, branch and acceptance hooks); `test_solution_derivatives.FiniteDifferenceHelperTests`, and the MI-31, MI-33 and MI-35 tests | verified |
| MR-07-07 | Bilevel objective wrapper | `numerics.BilevelObjective` (outer value and gradient, inner status propagation, a KKT-accuracy gate, a budget, separate counts); `test_solution_derivatives.BilevelTests`. `BilevelObjective.approximate` and `regularized_kkt_solution_map` (ADR-0449): the opt-in Tikhonov approximation, never certified, with the regularization and the label recorded and the difference to the certified derivative reported where it exists (`test_solution_derivatives_operator.RegularizedRateTests`, `RegularizedNeverCertifiedTests`, `RegularizedNonKKTRecordTests`, `RegularizedDegenerateTests`, `ApproximateBilevelTests`). Open: the result can be wrong where the certified route refuses (MI-34), and the record test has the limit O1 of the findings | verified |
| MR-07-08 | Batched directions and factor reuse | `NLPSolutionMap.jvp_many`, `vjp_many` and `primal_jacobian` reuse the one factorization and report factorizations and solves apart from callback evaluations (`test_nlp_solution_adapter.BatchedTests.test_batched_equals_single_solves_with_one_factorization`); `resolve_check` re-solves from one cold start with an active-set check (`ResolveTests`: branch exclusion, step study, a wrong derivative is detected). Verified for the dense path | verified |
| MR-07-09 | Dot-product and Taylor checks as shared helpers | m11: `tests/linalg_helpers.py` adds them to the test tree | verified |
| MR-07-10 | Gradient provider for implicit and ODE routes | Audit: partial. `inverse.AdaptiveAdjointProvider` (ADR-0443) satisfies `GradientProvider` with `exact=False` (`test_adaptive_adjoint.ProviderTests`); the implicit-derivative routes have no providers of their own | partial |
| MR-07-11 | Fixtures MI-31 to MI-36 | All six pass; see the fixture table | verified |
| MR-08-01 | Reduced functional, reduced gradient, residual model, state-solve result | `inverse.ReducedFunctional`, `ReducedGradient`, `ResidualModel`, `StateSolveResult` (ADR-0423): separate state and adjoint counts, state and adjoint residuals recomputed from products, a cache keyed on type and value (`test_reduced_functional.CacheTests`, `Mi37PoissonControlTests`, `StateAcceptanceTests`). Verified for the dense, tridiagonal and RK4 cases tested; CSR appears only as the `matvec` inside the hand-written bar model of MI-39, not through `affine_residual_model`, so no CSR coverage is claimed. A Newton-Krylov state solver with an approximate preconditioner is not included | verified |
| MR-08-02 | Adaptive steps, events and resets in the RK4 adjoints | `inverse.Rk4ReducedFunctional` wraps the fixed-step adjoint with checkpoint intervals (`test_reduced_functional.Mi40OdeIdentificationTests`). `inverse.adaptive_adjoint_gradient` (ADR-0443) integrates with an embedded pair and a controller and differentiates the accepted mesh: the exact discrete adjoint of the frozen mesh against the exact rational map, forward sensitivity and a central difference, checkpoint counts, the gap to the adaptive map measured and reported (`test_adaptive_adjoint`). Events and resets in the fixed-step RK4 routes with one event: the jump terms and the cotangent against closed forms (ADR-0462; row MR-08-03). Not covered: several events, differentiating the controller, implicit or stiff integrators, dense output, optimal checkpointing, any bound on the frozen-versus-adaptive gap, events inside the adaptive adjoint, and events and resets are not wired into `inverse.Rk4ReducedFunctional` | partial |
| MR-08-03 | Event sensitivity, transversality, grazing | `numerics.rk4_event_sensitivity`, `rk4_event_adjoint_gradient`, `rk4_event_reset_sensitivity` and `rk4_event_reset_adjoint_gradient` (ADR-0345, ADR-0369, ADR-0378) against hand-derived closed forms (ADR-0462; `test_event_sensitivity_acceptance`): the falling body with restitution exact to rounding (event time, `dt*/dtheta`, event rate, event state sensitivity, forward and reverse gradients, impact in the first step or on a grid point); a linear decay with a threshold, where the derivative error falls per halving of the step by more than 4 for the locator and more than 12 for the flow from `0.05` to `0.0125` (the orders themselves are not asserted); the transversality threshold on a tunable linear flow (refused if and only if `tol >= eps/(2 - eps)`, forward and reverse); a grazing touch refused by all four routes, an unresolved dip refused, a near miss reported as not found (`EventNotFoundError`, now exported from `numerics`). The existing `test_ode_event_*` and `test_gradient_provider` tests run green. Not covered: several events, mode changes, adaptive steps, implicit integrators, and a label on a near-grazing result other than `event_rate` | verified |
| MR-08-04 | RK4 adjoint and checkpointing | `numerics.rk4_adjoint_gradient`; `tests/test_gradient_provider.py` (green) | verified |
| MR-08-05 | Gauss-Newton Hessian action operator and posterior covariance | `inverse.GaussNewtonOperator` (symmetric operator from Jacobian products and covariance solves, counts of `J` and `J'` apart), columns checked against an exact `Fraction` Hessian (`test_goal_posterior.OperatorTests`); goal variance by CG or MINRES (`DenseExactTests`, `Mi41Tests`) (ADR-0424). ADR-0444: `posterior_covariance_action` (conjugate gradients with success on the recomputed residual), `low_rank_laplace_posterior` (covariance actions, square-root action and samples; dense, randomized and Lanczos routes) against exact `Fraction` covariances for diagonal, non-diagonal and non-square prior factors, and a sample-covariance band (`test_laplace_posterior.Mi41Tests`, `LowRankTests`, `LargeNoDenseTests`). Not covered: a full posterior covariance matrix as one call (columns by actions) | verified |
| MR-08-06 | Laplace approximation | Four routes are audited against exact references (ADR-0448; `test_math_infra_existing_routes`): `inverse.benchmarks.inference_comparison.laplace_fit` (it accepts only an `ExpansionInferenceProblem`; Gauss-Newton Hessian as labelled), `measurement.design.laplace_information_gain`, `inverse.laplace_approximation` and `stats.inference.laplace_approximation`, in the linear Gaussian case or for a Gaussian target (`LaplaceLinearGaussianTests`, `LaplaceInformationGainTests`, `InverseLaplaceApproximationTests`, `InferenceLaplaceApproximationTests`; existing `test_benchmark_inference` and `test_laplace_nonlinear` run green). Accuracy for strongly nonlinear problems is not claimed. Other routes of this kind exist and were not audited | verified |
| MR-08-07 | Matrix-free goal covariance, linear and nonlinear | Linear: verified against exact `Fraction` values (`test_goal_posterior.DenseExactTests`, `Mi41Tests`, and `n = 10^4` in `LargeNoDenseTests`). Nonlinear: the Gauss-Newton value is labelled a Laplace approximation, and its gap to the true posterior variance of `G(m) = m^2` is demonstrated (`LabelTests.test_laplace_value_differs_from_the_quadrature_posterior`). `inverse.laplace_importance_correction` (ADR-0444) is a nonlinear estimator labelled an estimate, with effective sample size and a delta-method standard error, tested against one-dimensional quadrature for `G = m^2` (`test_laplace_posterior.ImportanceCorrectionTests`); around one mode of a multimodal posterior it gives a confident wrong answer, and infinite weight variance can make the standard error mislead | partial |
| MR-08-08 | Trace estimators, information gain, prior-whitened eigenvalue information gain | `inverse.LowRankLaplacePosterior.information_gain` (ADR-0444): `1/2 sum log(1 + lambda_i)`, labelled `exact` only for a complete exact spectrum and a lower bound otherwise (`test_laplace_posterior.Mi41Tests.test_information_gain_is_half_log_fifty`, `LowRankTests`, `InformationGainComparisonTests`, a Ritz-level lower-bound test); the trace estimator is `hutchinson_trace` (MR-03-11); a stochastic log-determinant is not provided | verified |
| MR-08-09 | Structured Gaussian source model and 4D-Var with Gauss-Newton covariances | `uq.LinearSourceModel`, `uq.SourceGraph` and `inverse.assimilation.four_dimensional_variational`, `incremental_four_dimensional_variational` and `weak_constraint_four_dimensional_variational` against `Fraction` posteriors, evidence, goal gain and block covariances (ADR-0448; `StructuredSourceModelTests`, `FourDimensionalVariationalLinearTests`; existing `test_linear_source_model`, `test_four_dimensional_variational`). Verified for the linear case: the Gauss-Newton covariance of a nonlinear problem is an approximation and is not compared with a posterior | verified |
| MR-08-10 | Fixtures MI-37 to MI-41 | All five pass; see the fixture table | verified |
| MR-09-01 | Manifold protocol | `numerics.optimize.Manifold`, `TransportManifold` and `HessianManifold` protocols, `check_retraction` (ADR-0389); `test_riemannian.ProtocolTests`, `RetractionCheckSmallStepTests` | verified |
| MR-09-02 | Sphere, Stiefel, SO(3), SPD, product manifolds | `EuclideanSpace`, `Sphere`, `Stiefel` (QR retraction with a positive diagonal, rank loss refused), `SpecialOrthogonal3` (Rodrigues retraction), `ProductManifold` (sum metric) and `SymmetricPositiveDefinite` (affine-invariant metric, exponential and quadratic retractions, a refused indefinite point, ADR-0425; `test_riemannian_spd_trust_region.MI45ScalarAndMatrixGeodesics`, `MetricAndGradient`, `TaylorChecks`): verified. The polar retraction (`Stiefel.polar_retract`, `PolarStiefel`, ADR-0442, EQ-OPT-RIEM-011) is the closest orthonormal matrix, equals the sphere retraction for `p = 1`, has the stated first and second order Taylor behaviour and stays on the manifold for long steps or is refused (`test_riemannian_lbfgs.PolarRetractionTests`). A product with an SPD factor is accepted (ADR-0458): the sum metric uses the affine-invariant metric on the SPD block, and the gradient map, retraction, Hessian action, frame and tangent basis act per factor and equal the single-factor classes to 1e-12 (`test_product_spd_manifold.FactorAgreement`); Taylor checks of the product retraction (`check_retraction` consistent, Hessian slope near 3); on `S^2 x SPD(2)` with `x'Ax + tr(Q^-1 P) - log det P` the trust region reaches the closed-form minimum `3 - log det Q` at `(+-e1, Q)` from six starts and the Hessian spectrum at the minimum is `{1, 1, 1, 2, 8}` (`SolversOnTheProduct`); steepest descent minimizes `x'Ax + d(P, Q)^2` (value 1) and the escape test leaves the saddle `(e2, Q)`. A mutant with the Euclidean metric on the SPD block and a plain projection as its gradient fail the per-factor test, the gradient-map comparison and the spectrum test, and the Hessian action without its connection term fails the second-order check. Open and stated: the SPD class has no vector transport, so the conjugate gradient and L-BFGS do not run on such a product; this is a property of the SPD class, not of the product, and the row text lists metric, gradient, retraction and trust region | verified |
| MR-09-03 | Riemannian steepest descent, conjugate gradient, trust region | `riemannian_steepest_descent` and `riemannian_conjugate_gradient` (Polak-Ribiere plus or Fletcher-Reeves, projection transport, descent reset, Armijo along the retraction) are verified; no strong-Wolfe theory is claimed. `riemannian_trust_region` (Steihaug tangent subproblem, ratio test, optional negative-curvature escape) is verified on the sphere, Stiefel, SO(3), a product, Euclidean space and SPD (`test_riemannian_spd_trust_region.MI42SphereTrustRegion`, `MI43StiefelTrustRegion`, `OtherManifolds`, `KarcherMeans`; ADR-0425). `riemannian_lbfgs` (ADR-0442, EQ-OPT-RIEM-012) is verified on the sphere and on Stiefel with both retractions: the two-loop recursion against an explicit BFGS matrix in `Fraction`, tangent and admissible memory pairs, closed-form optima, a natural curvature skip, and a wrong-sign transport that `check_vector_transport` flags (`test_riemannian_lbfgs`). Limits: Armijo search only, a projection transport that is not an isometry, no convergence theorem, the method source was not read, and no winner against conjugate gradients is asserted | verified |
| MR-09-04 | Fixtures MI-42 to MI-46 | All five pass (MI-45 since ADR-0425); see the fixture table | verified |
| MR-10-01 | Adam baseline | `numerics.optimize.adam_minimize` replayed exactly in `Fraction` (a 60-digit root), the first step, the bias corrections and the bookkeeping (ADR-0448; `test_math_infra_existing_routes.AdamReplayTests`; existing `test_networks_and_adam`). No convergence claim | verified |
| MR-10-02 | SGD, momentum SGD, SVRG, SAGA, projected SGD | `numerics.optimize.sgd_minimize`: plain, momentum, projected and Polyak-Ruppert-averaged SGD, `PowerDecayStep`, `box_gradient_mapping` (ADR-0390; `Mi47Tests`, `Mi48Tests`, `SgdRuleTests`); the result never claims `converged`. `numerics.optimize.svrg_minimize` and `saga_minimize` (ADR-0437) implement SVRG (options I and II) and SAGA with an optional box projection, counts, memory and failure accounting, checked against exact `Fraction` replays, the exact ridge and box optima and mutants. The convergence theorems cited (Johnson and Zhang, Theorem 1, option II, unconstrained; Defazio, Bach and Lacoste-Julien, Theorem 1, each component strongly convex) were read. `svrg_theorem_check` and `saga_theorem_check` (ADR-0456) check their hypotheses (option II and no box with `alpha < 1` for SVRG; the step `1 / (2 (mu n + L))`, `mu <= L` and a box as a proximal term for SAGA) and return the contraction factor or the reasons the theorem does not apply; the settings of ADR-0437's envelope tests are shown to lie outside the theorems (`alpha > 1`, least `m` = 83; step 1/30 above 1/36). On an exact ridge fixture (`mu = 1`, `L = 6`, `gamma = 17/8`, eigenvalues 9/8 and 19/8 exact) SVRG option II and SAGA (also on a box with an active coordinate) stay below the bounds: means over 40 seeds, and the tests assert only that the mean is below the bound (the ratios of the run, not asserted, were 0.28 to 6e-5 for SVRG and 0.08 to 1.5e-4 for SAGA) (`test_stochastic_hypotheses`). Not covered: SAGA Theorem 2 and the strongly-convex-on-average remark, projected SVRG and option I (no theorem read), non-quadratic fixtures; no rate is fitted | partial |
| MR-10-03 | SAA fixed-batch wrapper and scenario provider with immutable sample identifiers | `numerics.optimize.ScenarioProvider`, `ScenarioSet`, `SampleAverageObjective`, `solve_saa`, `replicated_saa` (ADR-0390): identifiers and seeds independent of the executor and the worker count (serial, thread, and process with 2 workers); fidelity and units are labels, with no unit conversion; `ScenarioLineageTests`, `ReplicatedSaaTests` | verified |
| MR-10-04 | Failure accounting with no silent drop; streaming moments | Failed and nonfinite scenarios are counted under a declared rule (`Mi51Tests`). The variance-reduced methods count and refuse non-finite components and undo the step that reached a failing point (`test_variance_reduced.NonfiniteTests`); the full pass of SVRG accumulates in streaming exact sums. The SAA routes report their sample mean, variance and standard error through the streaming accumulators: `SAAResult.value_streaming`, `loss_variance` and `value_standard_error` (`WeightedRunningMoments`, reliability variance, effective sample size) and `SAAValidationReport.lower_bound_streaming`, `holdout_values_streaming` and `holdout_ses_streaming` (`RunningMoments`), each checked against exact `Fraction` moments of the losses at the returned point (equal and unequal weights, the `exclude` and `penalty` policies, one scenario, holdout and lower bound); the earlier fields keep their `math.fsum` values (ADR-0456; `test_stochastic_hypotheses.StreamingSaaTests`). The streaming import is inside functions to avoid a circular package import. Open: the minibatch routes `streaming_objective` and `SampleAverageObjective.batch_value_and_gradient` still return `fsum` means without a variance, and SGD's own noise estimates are not streaming | partial |
| MR-10-05 | CVaR value, VaR, expected shortfall | `engineering.risk.conditional_value_at_risk`; `tests/test_risk_analysis.py` (green); m11: MI-49 values at three levels | verified |
| MR-10-06 | Mean-variance objective and gradient | `engineering.risk.mean_variance_objective` with the gradient in the scenario losses, for the scenario law and for an equally weighted sample (ADR-0391); `test_risk_cvar_dro.MeanVarianceTest` | verified |
| MR-10-07 | Bounded confidence sequences for stopping | `measurement.design.hoeffding_confidence_sequence`, `empirical_bernstein_confidence_sequence` and `hedged_capital_confidence_sequence` (ADR-0448): verified together with the existing exact tests (`test_design_betting_sequences`: `BetsTests`, `ClosedFormTests`, `SupermartingaleTests`, `HedgedCapitalTests`). The new coverage tests alone (`BoundedConfidenceSequenceTests`) are partial: the band has power to detect a miss probability above about 0.2, not a radius too small by 25 percent and not a level of `2 alpha`. The sequences were conservative on the two laws tested | verified |
| MR-10-08 | Fixtures MI-47 to MI-52 | MI-47 to MI-52 pass; see the fixture table | verified |
| MR-11-01 | Ellipsoid and box robust counterparts | `engineering.reliability.robust_affine_support`, `robust_affine_constraint`, `EllipsoidalUncertainty`, `BoxUncertainty` (ADR-0392): exact worst case of an affine constraint and its maximizing point (`test_robust_counterparts.EllipsoidTests`, `BoxTests`). Nonlinear sets and polytope support by linear programming are not implemented | verified |
| MR-11-02 | Finite-scenario minimax epigraph | `engineering.reliability.minimize_scenario_maximum` through the epigraph; local, `certified` is always false, and `converged` also needs a multiplier sum of 1 and a stationary `x` (`ScenarioMinimaxTests`); `engineering.reliability.sampled_worst_case` is a lower bound only (`SampledSearchTests`) | verified |
| MR-11-03 | Gaussian linear chance constraint | `engineering.reliability.normal_linear_chance_margin`; `tests/test_chance_constraints_and_rbdo.py` (green); m11: MI-54 (the library margin is the negative of the oracle margin, see notes) | verified |
| MR-11-04 | Distribution-free (Cantelli) chance margin | `engineering.reliability.distribution_free_chance_margin`; test module run green | verified |
| MR-11-05 | Scenario approach sample size and bounds | `engineering.reliability.scenario_confidence`, `scenario_sample_size`, `scenario_violation_bound` and `scenario_posterior_violation_bound` against exact binomial tails, with the closed forms at `d = 1, 2` simulated (ADR-0448; `test_math_infra_existing_routes.ScenarioApproachTests`; existing `test_chance_constraints_and_rbdo`). `explicit_size` is a sufficient size from a Chernoff bound, about twice the exact size for small `d` (120 against 59 at `d = 1`, `eps = beta = 0.05`) | verified |
| MR-11-06 | One-sided Clopper-Pearson bound | `stats.inference.clopper_pearson_bound`; m11: MI-58 smallest sample 2995, bound at 2994 and 2995 | verified |
| MR-11-07 | Zero-failure sample size as a named function | `stats.inference.zero_failure_sample_size` (ADR-0392): `n = 2995` for 0.95 and 1e-3, exact ties decided in fractions for `n <= 4096`, no neighbour search from `2^53` on (`ZeroFailureTests`) | verified |
| MR-11-08 | Total-variation and KL ambiguity DRO, Wasserstein DRO, simplex projection | Total-variation (L1) and Kullback-Leibler ambiguity: `engineering.risk.worst_case_expectation_tv` and `worst_case_expectation_kl` (ADR-0391; `TotalVariationTest`, `KLTest`, `KLSmallRadiusTest`). Wasserstein DRO on a finite support is implemented as an exact transport linear program (`engineering.risk.worst_case_expectation_wasserstein`, ADR-0441, EQ-RISK-DRO-003; `test_wasserstein_dro.HandSolvedTests`, `IndependentRouteTests`, `StructureTests`, `ReportedRadiusTests`). The radius is an input and is not calibrated. Euclidean projection onto the simplex or a scaled simplex: `engineering.risk.project_onto_simplex` (ADR-0457, EQ-RISK-DRO-004; exact `Fraction` arithmetic; `test_dro_simplex_lipschitz.SimplexHandCases`, `SimplexIndependentRoutes` (exact bisection on the threshold, enumeration of supports, optimality conditions, random feasible points, agreement with `stats.causal.project_to_simplex`), `SimplexRefusals`). Lipschitz closed form of type-1 Wasserstein DRO: `engineering.risk.worst_case_expectation_wasserstein_lipschitz` (ADR-0457, EQ-RISK-DRO-005; derived in the ADR with a proof, the published theorem not read; the hypotheses are declared and checked in code; `LipschitzClosedForm`: hand cases, the transport program on nested grids increasing to the form, random piecewise-linear K-Lipschitz losses with one to four kinks (that family only, not every Lipschitz loss), l1 and linf constants; `LipschitzRefusals`). Open: the published theorem for Lipschitz losses compared with the derivation, Wasserstein duality for continuous or moment-constrained supports, a growth rate below the Lipschitz constant, an order above one, large supports (the tableau is dense), and a first-order or network-flow solver | partial |
| MR-11-09 | Fixtures MI-53 to MI-58 | MI-53 to MI-58 pass; see the fixture table | verified |
| MR-12-01 | Oracle registry and generator | `tests/test_oracle_registry.py`; not touched here | verified |
| MR-12-02 | Independent producer pattern and AF-01 to AF-15 harness | `tests/engineering_oracles.py`, `tests/test_engineering_acceptance_fixtures.py`; m11 follows the same pattern for MI-01 to MI-58 | verified |
| MR-12-03 | Taylor-remainder and adjoint dot tests as shared test code | m11: `tests/linalg_helpers.py` | verified |
| MR-12-04 | Mutation checks | `tools/mutation_check.py` (ADR-0447): a textual mutation runner on a temporary copy of `src/` with a baseline run, the verdicts `killed`, `survived`, `invalid` and `error`, and a digest that shows the source and test trees unchanged (`test_verification_helpers.SyntheticRepositoryTests`, `ReplacementTests`); eight mutants from earlier reviews are all killed (slow tier: `DefaultMutantListTests`; one real mutant in the default run). m11 also records negative controls in the test module (wrong gradient, wrong transpose, wrong multiplier map, dense materialization). Extended (ADR-0459): 30 more mutants over 19 modules of the first three waves (sign flips, wrong transposes, an off-by-one, a missing normalisation; `numerics.linalg.sparse`, `gmres`, `kkt`, `incomplete_factorization`, `sparse_factorization`, `sparse_lu`, `minres_qlp`; `numerics.optimize.convex.equality_qp`, `convex.inequality_qp`, `constrained.interior_point`, `constrained.sqp`, `manifold.spd`, `manifold.trust_region`, `manifold.embedded`, `stochastic.sgd`, `unconstrained.box_projected`; `numerics.implicit.kkt`; `inverse.adjoint.reduced`; `engineering.risk.measures.cvar_optimization`), every one killed (38 of 38 with the first eight; none survived), each by a named test (`test_verification_m5.KILLERS`; the slow tier runs each mutant against its one test). Link to `tests/oracle_mutations.py`: the two lists keep their formats, and `Mutant.registry_key` with `mutation_check.catalogue()` and `--catalogue` show both in one table with counterparts; four of the eight in-memory defects have a text counterpart (`CatalogueTests`). Open: four in-memory defects have no text counterpart, the modules of the first three waves without an exact-fixture test were not mutated, and there are no mutants for waves 4 and 5 | partial |
| MR-12-05 | Stale-cache and invalidation checks | `tests/linalg_helpers.stale_cache_check` and `assert_cache_invalidated` (ADR-0447; `test_verification_helpers.StaleCacheHelperTests`, `RealCacheTests`) applied to `numerics.EvaluationContext` (state outside the key is invisible by design), to `inverse.benchmarks.orbit` (`LinearizationCacheTest`) and to `inverse.EllipticDiffusion1D`, where it found a real defect, fixed together with the same defect of `EllipticDiffusion2D` (`EllipticDiffusionBoundaryTests`, `EllipticDiffusion2DAttributeTests`). Applied (ADR-0459) to `inverse.adjoint.ode.SimulatorAdapter` (found and fixed: the cache key ignored the sign of zero, and `jvp` and `vjp` counted hits as executions; `test_verification_m5.SimulatorAdapterStaleCacheTests`), to `inverse.ReducedFunctional` (state behind the callbacks needs `model_version` or `invalidate`, by design; `ReducedFunctionalCacheTests`) and to `inverse.linear.proximal._Misfit` (a latent defect, fixed: the one-entry cache is keyed on the identity of `data` and `operator` as well as the point; `ProximalMisfitCacheTests`). `numerics.ode` has no cache, and the remaining caches found by search in `inverse`, `numerics.ode` and `numerics.autodiff` are keyed on private state or on pure arguments (listed in the ADR). Open: the search covered those three packages only; the Laplace and sampling targets and the orbit and elliptic models hold a model by reference, so a change of the model's own state is outside their key (documented) | partial |
| MR-12-06 | Benchmark harness, performance profile, result records | `benchmarks.harness` (`run_one`, `run_benchmarks`, `aggregate`) and `numerics.performance_profile` against hand tables and the definition in `Fraction` (ADR-0448; `test_math_infra_existing_routes.PerformanceProfileTests`, `BenchmarkHarnessRecordTests`; existing `test_profiles_and_reference`, `test_profile_extended`, `test_benchmarks`) | verified |
| MR-12-07 | Timing, memory, process RSS, dense-versus-matrix-free guard, sparse storage | `core.measure_resources`, `ResourceRecord`, `rss_snapshot` (ADR-0447; `test_verification_helpers.RssTests`, `MeasureResourcesTests`): every wall time, the `tracemalloc` peak of one extra run and the process RSS before, after and peak, each with its method; the tests assert positivity, ordering and growth under a known allocation, never a time. The dense-versus-matrix-free guard exists (`no_dense_guard`, ADR-0393; MR-01-16). `tools/benchmark_hot_paths.py --records FILE [--trace-memory]` emits one `core.ResourceRecord` per workload through `resource_workloads` (ADR-0459; `test_verification_m5.HotPathRecordsTests`: fields, methods, number of calls, JSON, digest, finite and non-negative wall times; one real workload in the slow tier). Open: macOS has only the peak (`getrusage`, not unit-tested), native buffers are outside `tracemalloc`, timing of sparse storage is not recorded, and the other harnesses (`time_dense_backend.py`, `inverse_benchmark_matrix.py`) do not use the record | partial |
| MR-12-08 | Lean formalization targets (Schur algebra, KKT elimination, scaling identity) | Audit: no existing theorem; not started | proposed |
| MR-12-09 | Preregistration of statistical targets | `core.Preregistration` and `check_preregistration` (ADR-0450): the record, its digest, and the refusal of a missing, unsupplied, changed or late record (`test_campaign_report.PreregistrationTests`). A record can carry a computable sample size rule (ADR-0460; `parameters["sample_size_computation"]`): a normal-theory half-width of a mean, the exact Clopper-Pearson half-width or one-sided margin of a proportion at the worst case or at a planned count, and the zero-failure size. The rule is part of the digest, and `check_preregistration` recomputes it and refuses a declared size it does not give (`test_preregistration_rules`: an exact integer search of the limits, the beta-quantile interval, a `Fraction` search, the existing `zero_failure_sample_size` and `success_run_sample_size`, and the 2^53 guard at violation levels 1e-17 and 1e-18). Open: a power rule (the replication count to detect an undercoverage is not computed; the rules give precision), a Student-t mean rule, use by the existing calibration scripts (`benchmarks/mcmc_mlmc_calibration.py` and others keep their own fingerprints), and the time order, which rests on caller-supplied time stamps | partial |
| MR-13-01 | Common campaign report | `core.CampaignReport`, `validate_campaign_report` and `load_stored_campaign_report` (ADR-0450): the record, the schema check, the JSON and Markdown outputs and the adapter for the stored results of B1 to B4 (`test_campaign_report.StoredCaseTests`, round trip, source digest recomputed with `hashlib`). Not covered: a runner for the stored command (it is recorded, not executed), plots, and a reading of release-evidence or dataset manifests (no commit is held by a stored result) | verified |
| MR-13-02 | Campaign ledger, dataset manifests, checkpoint and run executor | `workflow.ExperimentCampaign` (chain, `to_json`, `from_json`, `ingest_manifest`), `measurement.DatasetManifest` and `core.run_blocks` against digests recomputed with `json` and `hashlib` (ADR-0448; `test_math_infra_existing_routes.CampaignLedgerTests`, `DatasetManifestTests`, `CheckpointExecutorTests`). The campaign record is a hash chain without an external anchor: an author who recomputes every hash produces a record that loads, and only a head hash kept elsewhere detects it. The process executor, timeouts and retries are covered by the existing test files only | verified |
| MR-13-03 | Four end-to-end studies B1 to B4 | Four studies with stored reports, fast tests and notes (ADR-0433 to ADR-0436), each a study and not a library capability. B1 (`test_case_b1_inverse_diffusion`): inverse crime avoided and an exact-discrete case kept; dense, matrix-free and L-BFGS routes compared (L-BFGS did not reach its tolerance); gradient Taylor test; forward-map mesh refinement; goal covariance against dense solves; prior strength chosen on validation data with the test data scored once; no two-dimensional case. B2 (`test_case_b2_elastic_bar`): the deterministic part is verified against an exact rational enumeration (`ExactSolutionTests`, `InteriorPointTests`, `AssemblyTests`), the scenario study is a result and not a verified claim (`ScenarioStudyTests` check the optimality on the training sample, the independence of the test sample and the recomputation), a weak-duality bound certifies each CVaR design for its training sample only; the SQP route was not added to the case. B3 (`test_case_b3_dynamic_calibration`): the exact Kalman score against the RK4 reduced functional, forward sensitivity against the adjoint, checkpoint reproducibility, a positive decay bound, the Laplace approximation against an exact Gaussian benchmark and a grid posterior; the sensor design shows no significant gain over uniform spacing at 60 runs (partial); correlated noise and other truths or pilots are deferred. B4 (`test_case_b4_budgeted_design`): closed forms for every objective, separate objectives, scenario lineage, no fixed-sample interval after adaptive stopping, heuristic results labelled, sensitivity to the law and the radius (partial: the radius is swept, not calibrated); two-phase importance sampling is deferred (no second fidelity) | partial |
| MR-13-04 | Integration contracts for external projects | `docs/research/math-infrastructure-release/integration-contracts.md` (ADR-0450): every named API resolves, seven behaviours are checked and an example is executed (`test_campaign_report.ContractDocumentTests`, `ReducedFunctionalContractTests`, `OperatorContractTests`, `ImplicitDerivativeContractTests`, `SolverContractTests`, `ProviderContractTests`, `ReportContractTests`). Not covered: adapters for other repositories (opt-in), a sparse-matrix import example beyond `LinearOperator` | verified |
| MR-13-05 | Staged release checklist and handoff report | A staged checklist G0 to G5 and a handoff template with the matrix of MI-01 to MI-58 (ADR-0450). `test_release_evidence_m5` runs the checklist: every named test module and file and the two cheap commands by default, and with `UNCERTIS_SLOW=1` the evidence manifest, `ruff`, `mypy`, the quick benchmarks and the wheel pipeline built from `git archive HEAD` (ADR-0463). A completed handoff report records one run at commit `25052f56`. Open: G0-2 with the listed command (the gate G0 is `open` in the report); Linux, Python 3.13 and the continuous run of the slow tier; the per-domain smoke script in the workflow; the build, metadata and member checks on one interpreter only | partial |

## Fixture table

Owner is the work package that implements the fixture's subject (m01 to m11
in the first wave, m12 to m19 in the second). The third wave (m20 to m31) adds
no fixture owner; it adds tests to the Test column of existing rows, and so does the
fourth (m32 to m42). `pass` means this checkout has a routine that answers the fixture and the
test named in the Test column compares it with the oracle (for MI-01 to MI-05,
tests the existing operator and derivative interfaces). `not implemented`
means no routine answers it yet: the oracle value exists and is self-verified
(its assertions run when the fixture is built), but no library result has been
compared with it. `LedgerConsistencyTest` resolves every name in the Test
column to real tests and refuses a `pass` whose tests are skipped or recorded
as expected failures.

| Fixture | Owner | Subject | Oracle | Test | Status |
|---|---|---|---|---|---|
| MI-01 | m11 | ``A = [[1, 2, 0], [0, -1, 3]]``, adjoint action and dot test | `mi_01` | ExistingOperatorContractTest.test_forward_and_transpose_products_are_exact; test_derivative_capabilities.DotTestTests.test_mi01_exact_products_and_dot | pass |
| MI-02 | m11 | ``f = 1/2 x'Qx``, ``Q = [[4, 1], [1, 3]]``, at ``x = (2, -1)`` | `mi_02` | ExistingDerivativeContractTest.test_quadratic_value_gradient_and_hessian_vector_products | pass |
| MI-03 | m11 | ``F(x) = (x1^2 + x2, x1 x2)`` at ``(2, 3)`` | `mi_03` | ExistingDerivativeContractTest.test_jacobian_products_are_exact | pass |
| MI-04 | m11 | variable scaling ``S = diag(1e-3, 1e3)`` with ``x = S z`` | `mi_04` | ScalingMapTest; ScalingRouteTest | pass |
| MI-05 | m11 | wrong transpose, stale cache and NaN callback | `mi_05` | ExistingOperatorContractTest.test_wrong_transpose_is_detected_with_the_exact_inner_products; NanNeverSucceedsTest; test_benchmark_orbit.LinearizationCacheTest; test_derivative_capabilities.DotTestTests.test_mi05_wrong_transpose_is_detected; test_derivative_capabilities.CachedProviderTests.test_mi05_stale_cache_after_model_version_change; test_derivative_capabilities.FailureStatusTests.test_nan_callback_is_nonfinite; test_evaluation_cache.InvalidationTests.test_stale_record_and_expected_key_are_refused | pass |
| MI-06 | m01 | sparse storage worked example of the specification | `mi_06` | test_linalg_sparse.Mi06FixtureTests; test_sparse_lu.SpecificationExampleTests.test_solve_and_transpose_solve_recover_x_in_every_configuration | pass |
| MI-07 | m03 | SPD ``A = [[4, 1], [1, 3]]``, ``b = (1, 2)``, ``x = (1/11, 7/11)`` | `mi_07` | LibraryAgreementTest.test_mi_07_conjugate_gradient_and_preconditioned_variant; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi07_exact_fractions_plain_and_jacobi; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi07_zero_rhs_and_exact_start_no_iterations; test_krylov_audit.SpdFixtureTests.test_mi07_spd_system_against_fractions | pass |
| MI-08 | m03 | symmetric indefinite ``[[0, 1], [1, 0]]``, ``b = (2, 3)`` | `mi_08` | LibraryAgreementTest.test_mi_08_minres_on_an_indefinite_system; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_cg_refuses_indefinite_swap_matrix; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_negative_curvature_on_first_direction; test_linalg_minres_preconditioned.ConjugateGradientAuditTests.test_mi08_zero_curvature_diag_one_minus_one; test_krylov_audit.ZeroDenominatorTests.test_zero_curvature_is_breakdown | pass |
| MI-09 | m02 | nonnormal ``A = [[1, 10, 0], [0, 1, 10], [0, 0, 1]]`` | `mi_09` | test_linalg_gmres.Mi09NonNormalTests | pass |
| MI-10 | none in this wave | rectangular ``A = [[1, 0], [0, 1], [1, 1]]``, ``b = (1, 2, 4)`` | `mi_10` | LibraryAgreementTest.test_mi_10_least_squares_plain_damped_and_rank_deficient; test_krylov_audit.SpdFixtureTests.test_mi10_rectangular_least_squares_against_fractions | pass |
| MI-11 | m02, m03, m18 | the Krylov test matrices of document 03 | `mi_11` | test_linalg_gmres.ExactAgreementTests; test_linalg_gmres.ScalingTests; test_linalg_gmres.PreconditionerTests; test_linalg_gmres.RestartTests; test_linalg_minres_preconditioned.PreconditionedMinresTests.test_indefinite_shifted_tridiagonal_with_spd_scaling; test_linalg_minres_preconditioned.PreconditionedMinresTests.test_ill_conditioned_diagonal_and_extreme_scaling; test_linalg_minres_preconditioned.PreconditionedMinresTests.test_preconditioner_contract_refusals; test_incomplete_factorization.NearDependentArnoldiTests; test_krylov_audit.ZeroDenominatorTests.test_scales_inside_the_supported_range_still_converge; test_krylov_audit.ZeroDenominatorTests.test_extreme_scales_end_without_exception_or_false_success; test_krylov_audit.TrueResidualGateTests.test_single_precision_operator_never_reports_a_false_success | pass |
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
| MI-23 | m12, m13 | ``min (x - 2)^2`` subject to ``x <= 1`` | `mi_23` | test_qp_active_set.Mi23Tests; test_interior_point.FixtureTests.test_mi23_active_inequality; test_interior_point.ProblemModelTests.test_sign_convention_residual_at_the_exact_points; test_sqp.FixtureTests.test_mi23_active_inequality; test_interior_point_sparse.FixtureTests.test_mi23_active_inequality; test_filter_line_search.SameFixturesTests.test_mi23_to_mi26 | pass |
| MI-24 | m12, m13 | ``min x^2 + y^2`` subject to ``x + y = 1``, ``L = f + lambda c`` | `mi_24` | test_interior_point.FixtureTests.test_mi24_equality_multiplier_sign; test_qp_active_set.EqualityMixTests.test_mi24_with_inactive_inequality; test_sqp.FixtureTests.test_mi24_equality_multiplier_sign; test_interior_point_sparse.FixtureTests.test_mi24_equality_multiplier_sign; test_filter_line_search.SameFixturesTests.test_mi23_to_mi26 | pass |
| MI-25 | m13 | ``min (x - 2)^2 + y^2`` on ``x^2 + y^2 <= 1`` | `mi_25` | test_interior_point.FixtureTests.test_mi25_nonlinear_active_constraint; test_interior_point.ProblemModelTests.test_lagrangian_hessian_of_mi25_is_two_plus_two_nu; test_sqp.FixtureTests.test_mi25_nonlinear_active_constraint; test_sqp.QuasiNewtonTests.test_bfgs_matrix_learns_the_lagrangian_hessian_not_the_objective_one; test_interior_point_sparse.FixtureTests.test_mi25_nonlinear_active_constraint; test_nlp_solution_adapter.FixtureTests.test_mi25_with_parameter_in_the_objective; test_filter_line_search.SameFixturesTests.test_mi23_to_mi26 | pass |
| MI-26 | m13 | ``min x^2`` subject to ``x^2 = 1`` | `mi_26` | test_interior_point.FixtureTests.test_mi26_two_local_roots_no_uniqueness_claim; test_sqp.FixtureTests.test_mi26_two_local_roots_no_uniqueness_claim; test_filter_line_search.SameFixturesTests.test_mi23_to_mi26 | pass |
| MI-27 | m12, m13 | ``min x^2`` subject to ``x >= 1`` and ``x <= 0`` | `mi_27` | test_qp_active_set.InfeasibleTests; test_interior_point.FixtureTests.test_mi27_infeasible_pair_has_a_checked_certificate; test_interior_point.FixtureTests.test_mi27_equality_pair_and_exact_certificate_of_non_dyadic_data; test_interior_point.FixtureTests.test_feasible_linear_system_gets_no_certificate; test_interior_point.FixtureTests.test_tampered_certificates_are_refused; test_sqp.FixtureTests.test_mi27_infeasible_pair_certified_only_by_the_linear_certificate; test_sqp.FixtureTests.test_nonlinear_infeasibility_is_never_certified; test_filter_line_search.SameFixturesTests.test_mi27_certificate_and_mi28_to_mi30 | pass |
| MI-28 | m13 | ``min x^2`` subject to ``x^2 = 0`` | `mi_28` | test_interior_point.FixtureTests.test_mi28_singular_jacobian_is_reported; test_sqp.FixtureTests.test_mi28_singular_jacobian_is_reported; test_filter_line_search.SameFixturesTests.test_mi27_certificate_and_mi28_to_mi30 | pass |
| MI-29 | m13 | ``min -log x`` on ``0 < x <= 2`` | `mi_29` | test_interior_point.FixtureTests.test_mi29_trial_outside_the_domain_is_rejected; test_sqp.FixtureTests.test_mi29_domain_trial_is_rejected_and_state_kept; test_interior_point_sparse.FixtureTests.test_mi29_domain_trial_rejected_and_bound_multiplier; test_filter_line_search.SameFixturesTests.test_mi27_certificate_and_mi28_to_mi30 | pass |
| MI-30 | m13 | redundant constraints, a weakly active bound, tiny scaled rows | `mi_30` | test_interior_point.FixtureTests.test_mi30_redundant_rows_weak_bound_and_row_scaling; test_interior_point.FixtureTests.test_tiny_row_needs_scaling; test_sqp.FixtureTests.test_mi30_weakly_active_bound_and_redundant_rows; test_filter_line_search.SameFixturesTests.test_mi27_certificate_and_mi28_to_mi30 | pass |
| MI-31 | m14 | ridge ``min 1/2 (x - theta)^2 + lambda x^2 / 2`` | `mi_31` | test_solution_derivatives.MI31RidgeTests; test_solution_derivatives.BilevelTests.test_mi_31_value_and_gradient | pass |
| MI-32 | m14 | ``min (x1^2 + x2^2)/2`` subject to ``x1 + x2 = theta`` | `mi_32` | test_solution_derivatives.MI32EqualityTests | pass |
| MI-33 | m14 | ``min (x - theta)^2 / 2`` subject to ``x >= 0`` | `mi_33` | test_solution_derivatives.MI33BoundTests; test_nlp_solution_adapter.FixtureTests.test_weakly_active_inequality_switch | pass |
| MI-34 | m14 | ``min (x - theta)^4``; singular inner Hessian | `mi_34` | test_solution_derivatives.MI34SingularTests | pass |
| MI-35 | m14 | ``min //x - (theta, 0)//^2 / 2`` subject to ``//x//^2 <= 1`` | `mi_35` | test_solution_derivatives.MI35CircleTests | pass |
| MI-36 | m14 | nonsymmetric residual ``R(z, theta) = A(theta) z - b`` | `mi_36` | test_solution_derivatives.MI36NonsymmetricTests | pass |
| MI-37 | m15 | 1D Poisson control, ``-u'' = m sin(pi x)``, ``u(0) = u(1) = 0`` | `mi_37` | test_reduced_functional.Mi37PoissonControlTests | pass |
| MI-38 | m15 | distributed thermal inverse problem on three nodes, all exact | `mi_38` | test_reduced_functional.Mi38ThermalInverseTests | pass |
| MI-39 | m15 | static bar with an end load, compliance and its gradient | `mi_39` | test_reduced_functional.Mi39StaticBarTests | pass |
| MI-40 | m15 | ODE parameter identification, ``x' = -a x``, fixed-step RK4 | `mi_40` | test_reduced_functional.Mi40OdeIdentificationTests | pass |
| MI-41 | m16 | linear Gaussian posterior with a goal | `mi_41` | test_goal_posterior.Mi41Tests; test_goal_posterior.LowRankTests; test_goal_posterior.LargeNoDenseTests.test_ten_thousand_unknowns; test_goal_posterior.DenseExactTests; test_goal_posterior.AnisotropicPriorTests; test_goal_posterior.AssumptionTests; test_goal_posterior.LowRankAccountingTests; test_laplace_posterior.Mi41Tests | pass |
| MI-42 | m07, m17 | Rayleigh quotient ``f = x'Dx`` on the sphere, ``D = diag(1, 2, 5)`` | `mi_42` | test_riemannian.MI42SphereRayleighTests; test_riemannian_spd_trust_region.MI42SphereTrustRegion; test_riemannian_lbfgs.RayleighTests.test_diagonal_1_2_5 | pass |
| MI-43 | m07, m17 | Stiefel PCA ``f = -tr(X'CX)``, ``C = diag(5, 3, 1)``, ``p = 2`` | `mi_43` | test_riemannian.MI43StiefelPCATests; test_riemannian_spd_trust_region.MI43StiefelTrustRegion; test_riemannian_lbfgs.BrockettTests.test_qr_retraction; test_riemannian_lbfgs.BrockettTests.test_polar_retraction | pass |
| MI-44 | m07, m17 | SO(3) orthogonal Procrustes ``f = //R - R0//_F^2 / 2`` | `mi_44` | test_riemannian.MI44ProcrustesTests; test_riemannian_spd_trust_region.OtherManifolds.test_so3_procrustes | pass |
| MI-45 | m17 | SPD manifold with the affine-invariant metric | `mi_45` | test_riemannian_spd_trust_region.MI45ScalarAndMatrixGeodesics; test_riemannian_spd_trust_region.MetricAndGradient | pass |
| MI-46 | m07, m17 | product manifold ``S^1 x R^2`` with a cross-coupled objective | `mi_46` | test_riemannian.MI46ProductTests; test_riemannian_spd_trust_region.OtherManifolds.test_product_sphere_times_euclidean_mi46; test_product_spd_manifold.FactorAgreement | pass |
| MI-47 | m08 | ``xi in {-1, 3}`` equiprobable, ``f = (x - xi)^2/2`` | `mi_47` | test_sgd_saa.Mi47Tests; test_variance_reduced.FixtureThroughFiniteSumTests.test_mi47_two_point_mean | pass |
| MI-48 | m08 | ``x in [0, 1]``, ``xi in {2, 4}`` equiprobable, ``f = (x - xi)^2/2`` | `mi_48` | test_sgd_saa.Mi48Tests; test_variance_reduced.FixtureThroughFiniteSumTests.test_mi48_box_optimum_at_the_bound | pass |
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
  functions in `numerics.autodiff.products`; no provider declares which of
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
slow tier (`UNCERTIS_SLOW=1`), which the default run skips, and a skip is not a
pass.

Fixture status totals (58 fixtures): before the first wave of packages, 11
`pass`, 0 `partial` and 47 `not implemented`; after the first wave, 35 `pass`,
2 `partial` (MI-11, MI-17) and 21 `not implemented`; after the second wave (m12
to m19), 57 `pass`, 1 `partial` (MI-17) and 0 `not implemented`. MI-19, MI-23 to MI-41 and
MI-45 moved from `not implemented` to `pass`, and MI-11 from `partial` to `pass`.
MI-17 stays `partial`: the `n = 10^5` cases run in the slow tier only.
After the third wave (m20 to m31) the totals are the same, 57 `pass`, 1
`partial` (MI-17) and 0 `not implemented`: no fixture changed status. Fourteen
fixture rows (MI-01, MI-05, MI-06, MI-23 to MI-30, MI-33, MI-47, MI-48) gained
tests in the Test column, from the SQP route, the sparse interior point, the
adapter, the sparse LU, the derivative-capability provider and the
variance-reduced methods.

After the fourth wave (m32 to m42, eleven packages merged so far) the totals are
again 57 `pass`, 1 `partial` (MI-17) and 0 `not implemented`: no fixture changed
status. Fifteen fixture rows (MI-07, MI-08, MI-10, MI-11, MI-23 to MI-30, MI-41,
MI-42 and MI-43) gained tests in the Test column, from the audit of the Krylov
layer, the filter route of the interior-point method, the Laplace posterior and
the Riemannian L-BFGS method. The wave adds no fixture owner; its other fixtures
are listed per package.

After the fifth wave (m43 to m52, ten packages) the totals are
again 57 `pass`, 1 `partial` (MI-17) and 0 `not implemented`: no fixture changed
status. MI-46 gained `test_product_spd_manifold.FactorAgreement` in the Test
column (the product manifold with an SPD factor). MI-23 to MI-30 pass unchanged
with the default path of the interior-point method and with the second-order
correction switched on. The wave adds no fixture owner.

## Packages of wave 1

Each package ran its own test module. The counts below are from
`python -m unittest <module>` under Python 3.12.1 in this checkout, with
`PYTHONPATH="src;tests"`, after the packages were merged. The notes on negative
controls record wrong variants that were applied to a copy of the code one at a
time and restored; none is in the repository.

### m01: sparse storage (ADR-0383)

Module `numerics.linalg.sparse`; tests `tests/test_linalg_sparse.py`: 58 tests, OK, 2
skipped (the slow-tier cases at n = 10^5). Fixture MI-06 passes. Negative
controls that each failed at least one test: a wrong sign in the scatter
product, duplicates overwritten instead of summed, a transpose that visits the
rows in reverse, a shift that never inserts the diagonal, a Kronecker column
stride of `m_b` instead of `n_b`, a Poisson diagonal of 3, a bar that keeps the
fixed node, a column selection that ignores the requested order. Open: SciPy
interoperability and the sparse factorization are deferred; the 2D eigenmodes
are checked at 32^2 only.

### m02: restarted GMRES (ADR-0384)

Module `numerics.linalg.gmres`; tests `tests/test_linalg_gmres.py`: 47 tests, OK, 1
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

Modules `numerics.linalg.minres` and `numerics.linalg.krylov` (additive); tests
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

Modules `numerics.linalg.kkt` and `numerics.optimize.convex.equality_qp`; tests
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

Modules `numerics.optimize.unconstrained.lbfgs` and `numerics.optimize.unconstrained.box_projected`; tests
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

Module `numerics.optimize.operator_least_squares`; tests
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

Modules `numerics.optimize.manifold.embedded` and `numerics.optimize.manifold.first_order`; tests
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

Modules `numerics.optimize.stochastic.sgd` and `numerics.optimize.stochastic.sample_average`; tests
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

Modules `engineering.risk.measures.cvar_optimization` and `engineering.risk.measures.dro`; tests
`tests/test_risk_cvar_dro.py`: 46 tests, OK. MI-49, MI-56 and MI-57 pass. The
values of the three fixtures in the specification were correct as stated (CVaR 8;
worst weights `(0.3, 0.7)` and value 7, with 5 at radius 0 and 10 at radius 1).
The routines are compared with exact fraction tail filling, exhaustive
enumeration on a rational grid and 60- and 130-digit decimal solves. Eight
negative controls were each detected. Deferred: an epigraph LP solve inside an
optimizer, Wasserstein DRO and any calibration of the radius.

### m10: robust counterparts and zero-failure sample size (ADR-0392)

Modules `engineering.reliability.robust` and `stats.inference.testing.confidence`; tests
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

Module `numerics.implicit.scaling`; tests `tests/test_math_infra_contracts.py`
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

Module `numerics.optimize.convex.inequality_qp` and two repairs in `numerics.optimize.convex.equality_qp`; tests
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

Modules `numerics.optimize.constrained.nlp` and `numerics.optimize.constrained.interior_point`; tests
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

Module `numerics.implicit.kkt`; tests
`tests/test_solution_derivatives.py`: 69 tests, OK. MI-31 to MI-36 pass against
exact `Fraction` oracles. Fourteen source mutants were applied: eleven failed a
test at once, two survived the first tests and led to new tests that now fail,
and one (the module's own symmetry check) is not detected because `numerics.linalg.kkt`
refuses the same matrix first. Three entries of the findings table come from
this package. Open: no operator route for a large KKT matrix, no regularized
approximation, no derivative of a barrier solution, no adapter from a
nonlinear-program result (MR-07-05), and the default scales and thresholds of the
active-set classification are conventions of this package, not taken from a
source.

### m15: reduced-space adjoint gradients (ADR-0423)

Module `inverse.adjoint.reduced`; tests `tests/test_reduced_functional.py`:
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

Module `inverse.gaussian.goal_oriented`; tests `tests/test_goal_posterior.py`: 40 tests,
OK, 1 skipped (the memory check of the `n = 10^4` run, in the slow tier). MI-41
passes. The `n = 10^4` run is matrix-free and is compared with a Thomas solve.
The nonlinear Gauss-Newton value is labelled a Laplace approximation, and its
gap to the true posterior variance of `G(m) = m^2` is demonstrated. Open: no
SciPy comparison, the low-rank bound is not certified, one goal per call, and no
nonlinear posterior-variance estimator.

### m17: SPD manifold and Riemannian trust region (ADR-0425)

Modules `numerics.optimize.manifold.spd` and `numerics.optimize.riemannian_trust_region`;
tests `tests/test_riemannian_spd_trust_region.py`: 53 tests, OK. MI-45 passes;
the trust region also runs the sphere (MI-42), Stiefel (MI-43), SO(3) (MI-44)
and product (MI-46) problems, and Karcher means of two matrices are computed by
the trust region and by steepest descent. Ten mutants were applied; one (accept
every finite trial) survived the first tests and led to
`test_ratio_test_rejects_poor_steps`. The independent review found that the
first-order methods of `numerics.optimize.manifold.first_order` used `project_tangent` as the
gradient; that is repaired (see the findings table). Open: quasi-Newton with
transport on SPD, other SPD metrics, a Grassmann quotient and a polar
retraction; the dense escape test is for small manifolds only.

### m18: incomplete factorization and SSOR preconditioners (ADR-0426)

Module `numerics.linalg.incomplete_factorization`; tests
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

Module `numerics.linalg.sparse_factorization`; tests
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

## Packages of wave 3

Each package ran its own test module. The counts below are from
`python -m unittest <module>` under Python 3.12.1 in this checkout, with
`PYTHONPATH="src;tests"`, after the packages were merged. Negative controls
(mutants) were applied to a copy of the code one at a time and restored; none is
in the repository. The integrated cases (m25 to m28) are studies under
`benchmarks/`, with a stored report and a note each; they add no public API.

### m20: sequential quadratic programming (ADR-0428)

Module `numerics.optimize.constrained.sqp`; tests `tests/test_sqp.py`: 35 tests, OK. MI-23 to
MI-30 pass through the SQP route (both Hessian options, with exact `Fraction`
residuals for MI-23 to MI-25). Three further fixtures are not numbered: an
inconsistent linearization at a feasible problem (`ElasticAndShiftTests`, one
elastic iteration), a nonconvex Lagrangian Hessian with a recorded shift
(`ElasticAndShiftTests`) and the Maratos problem (`MaratosTests`, the correction
reduces the rejected trials from four starts). SQP agrees with
`minimize_interior_point` within `5e-8` (measured maximum `1.1e-8`) on MI-23,
MI-24, MI-25, MI-29 and five random QPs, and with an exact enumeration of 20
strictly convex QPs. Four mutants (the sign of the equality or the inequality
term in the BFGS gradient difference, the sign of the violation term of the
merit slope, negated QP inequality multipliers) each failed tests; after the
review, a build without the positive-definiteness guard failed 1 test and one
without the retry of the elastic QP failed 4. Open: a mutant that relabels a
stationary violation as `suspected_infeasible` whatever the probes say survives
the tests (the text of the label is tested, that branch is not); the hyperbola
`x y = 1` with the exact Hessian from `(-6, 6)` and `(6, -6)` ends in `stagnation`
after a convexification shift up to 8.2e3 (recorded, not investigated);
`solve_convex_qp` has no warm start, so every iteration solves its QP from
scratch; `NLPResult` was not reused (its fields are barrier-specific), so
`SQPResult` repeats the KKT record. See the findings for the helpers shared with
the interior-point module and for the relabelling in `minimize_interior_point`.

### m21: adapter from a nonlinear-program result to the solution map (ADR-0429)

Module `numerics.implicit.nlp_adapter`; tests
`tests/test_nlp_solution_adapter.py`: 28 tests, OK. MR-07-05 and MR-07-08
move to `verified` for the dense path. Fixtures with exact oracles: `min (x - p)^2`
with `x <= 1` (derivative 1, 0, and a refusal at the exactly weakly active
point), MI-25 with the parameter in the objective (`Fraction` solve of the
linearized KKT system and the closed form `(I - z z') / r`), an equality
quadratic, a Jacobian that depends on the parameter, and the layout of the bound
multipliers. The module sits in `numerics`, so it cannot import `numerics.optimize`:
it reads the problem and the result through protocols and recomputes the scaled
KKT residual, which the tests compare with `nlp_kkt_residual` (agreement to
`1e-12`, also with row, variable and objective scales). Nine mutants each failed
at least one test; two of them (the weak gate and the goal part) first survived
and led to the exactly weakly active record and the goal tests. An independent
review found the defect of `kkt_solution_map` listed in the findings, one
`margin_tolerance` replaced two thresholds, and each side of the bounds is
normalised on its own. Open: a parameter in the bounds, an operator route.

### m22: MINRES-QLP (ADR-0430)

Module `numerics.linalg.minres_qlp`; tests `tests/test_minres_qlp.py`: 36 tests, OK.
MR-03-12 moves to `partial`. The fixtures are not in the specification and are
not numbered `MI-`: `diag(1, 2, 0)` with a compatible and an incompatible right
side (`DiagonalFixtureTests`), the singular 1-D Neumann Laplacian of orders 4, 5,
6 and 8 with a compatible and an incompatible right side against an exact
`Fraction` pseudo-inverse (`NeumannFixtureTests`), a nonsingular indefinite system
(`NonsingularAgreementTests`) and a plain `minres` that is not minimum-length on
an incompatible case. A second exact route uses rank 1 to 4 rational spectra from
a Hadamard eigendecomposition (`HadamardSpectrumTests`), and example 7.1 of the
paper is run with its preconditioner (`PaperExampleTests`). Five mutants of the
first version failed 4 to 11 tests each. The printed Algorithm 1 has two
misprints that the tests detect by mutants (line 33 uses `w^(3)` where (5.8)
needs `w^(4)`; line 29 omits the nontrivial reflection at `k = 2`). After an
independent review the run ends at a negligible last pivot and a late `||A r||`
test returns `x_k` with `mu_k = 0`; the batteries of ADR-0430 (2400 random systems
and 600 mildly incompatible ones, numpy `pinv` reference) show 0 wrong
acceptances at the default tolerance and 12 not-converged `true_residual_check`
outcomes, none of them wrong. Open: no reorthogonalized variant; at `tolerance = 1e-8` the
review saw 34 of 3000 systems accepted as `residual_tolerance` with an answer
that is not the minimum-length solution (see the findings).

### m23: nonsymmetric sparse LU and SciPy interoperability (ADR-0431)

Module `numerics.linalg.sparse_lu`; tests `tests/test_sparse_lu.py`: 49 tests, OK, 1
skipped (the slow tier, `n = 10^5`). MR-02-06, MR-02-07 and MR-02-14 move to
`verified`. The document 02 example (MI-06) is factored in 24 configurations of
ordering, pattern and threshold against an exact `Fraction` Gauss-Jordan solve.
Exact factors, an exact threshold-pivoting reference that does not take the
module's permutation (40 matrices), structural-rank refusals (60 random
patterns), and the `n = 10^4` cases run under the dense guard. Five mutants
failed 1 to 15 fast tests each (no `P` in the transposed solve, a flipped
update sign, no pivoting, a transposed `U` solve without the diagonal division,
an ignored transpose flag), and four after the review (a whole-column scale, no
structural pre-check, ties to the largest row, a diagonal that is never
preferred). The review replaced the whole-column singularity scale by the largest
original entry among the candidate rows, and made the structural rank decide
before any numeric work. The function is `sparse_lu_factor`, because a function
named `sparse_lu` would shadow its module. Open: supernodes, symbolic reuse,
iterative refinement, a fill comparison with SciPy's ordering.

### m24: status vocabulary, evaluation cache and derivative capabilities (ADR-0432)

Modules `core.solver_status`, `numerics.autodiff.cache` and
`numerics.autodiff.capabilities`; tests `tests/test_solver_status.py` (12
tests), `tests/test_evaluation_cache.py` (18 tests) and
`tests/test_derivative_capabilities.py` (30 tests), all OK. MR-01-04,
MR-01-06 and MR-01-07 move to `verified`, MR-01-09 to `partial`. Fixture MI-05 is
exercised through the new provider: the exact inner products 3 and 3 for the
right transpose and 3 and -15 for a misread transpose, a stale cache after a
model-version change, and a non-finite callback. Four mutants each failed tests
(dot error forced to zero, a key change that keeps entries, an unknown external
name mapped to `converged`, NaN treated as finite). The review gave every provider
a unique cache kind, made `dot_test` and `symmetry_test` normalise their vectors
and refuse zero ones, and moved the audit to the whole tree by default. No
existing result class or route was migrated; the audit is a list of findings.

### m25: integrated case B1, inverse diffusion (ADR-0433)

Study `benchmarks/case_b1_inverse_diffusion.py`, report
`benchmarks/results/case_b1_inverse_diffusion.json`, note
`docs/research/integrated-cases/b1-inverse-diffusion.md`; tests
`tests/test_case_b1_inverse_diffusion.py`: 22 tests, OK. No MI fixture is
claimed. Requirement evidence is in MR-13-03. Findings: L-BFGS on the reduced
functional stops on its line search (full profile) or its resolution test
(reduced profile) above its tolerance of `1e-8`, while the dense and Krylov
routes reach their stops, and the three points agree to `2.2e-8`; the goal
posterior standard deviation omits the bias of the smoothness prior (the mean
z score of the third goal is about 1.75 over 30 draws, and 60 percent of the runs
have `|z| <= 2`); the dense Gauss-Newton first ran null iterations at the
rounding floor of the gradient and now stops on its step test. The memory ratio of
the dense route over the matrix-free route (1.94, 4.14, 8.73, 18.05 at 32 to 256
cells) is measured per route in a fresh interpreter; an earlier measurement on a
shared model was three times larger and was replaced. Two mutants (an adjoint
product with the wrong sign, a zeroed `Q_m`) failed tests. The stored JSON needed
one entry in `tools/oracle_registry_metadata.py`.

### m26: integrated case B2, constrained design of an elastic bar (ADR-0434)

Study `benchmarks/case_b2_elastic_bar.py`, report
`benchmarks/results/case_b2_elastic_bar.json`, note
`docs/research/integrated-cases/b2-elastic-bar.md`; tests
`tests/test_case_b2_elastic_bar.py`: 40 tests, OK. No MI fixture changes (the
static bar MI-39 is already `pass` in `test_reduced_functional`). The
deterministic design has an exact rational solution by water filling, confirmed
by enumeration of the active sets in exact arithmetic, and the interior-point
method reproduces it. Findings: a weakly active bound costs accuracy (design
error `7.8e-6` against `9.4e-10` or less in the other cases) because strict
complementarity fails; `solve_convex_qp` at the interior-point point of the
no-slack case returns `infeasible_certified` because that point violates the
volume row by rounding, while at the exact point it returns `converged`; the
weak-duality bound certifies the CVaR designs for their training sample only
(gap `1.0e-9` to `1.1e-8`). Four mutants (an area proportional to `sqrt(E)`, a
Hessian-vector product without the factor 2, a dropped element difference, a wrong
tail level in the CVaR problem) failed 12, 3, 3 and 2 tests. The stored JSON needed
the same registry entry as B1.

### m27: integrated case B3, dynamic calibration and sensor design (ADR-0435)

Study `benchmarks/case_b3_dynamic_calibration.py`, report
`benchmarks/results/case_b3_dynamic_calibration.json`, note
`docs/research/integrated-cases/b3-dynamic-calibration.md`; tests
`tests/test_case_b3_dynamic_calibration.py`: 22 tests, OK, 1 skipped
(slow tier). MI-40 is reused unchanged. Findings: greedy goal-oriented selection
is not optimal against enumeration on a thinned candidate set (goal variance
0.00100 against 0.00094), while greedy D and A hit the optimum there; out of
sample, the greedy designs improve on uniform spacing by 0.0013 to 0.0037 in rmse
with a Monte Carlo error of about 0.0023, at most 1.6 standard errors, so no gain
is shown at 60 runs; in the boundary scenario the intervals for the decay cover
118 of 120 runs (exact one-sided binomial p = 0.058, weak evidence alone);
`minimize_box_projected` converged in all of more than 360 fits and is a projected
method, not L-BFGS-B; noise correlation is not studied. In `Rk4ReducedFunctional`
a `vjp_y` that reads `theta` receives the parameter vector of the functional, so a
functional whose parameters are the initial state needs a closure (a usage point,
not a defect). A sign-flipped parameter product fails the Taylor test.

### m28: integrated case B4, design under a computational budget (ADR-0436)

Study `benchmarks/case_b4_budgeted_design.py`, report
`benchmarks/results/case_b4_budgeted_design.json`, note
`docs/research/integrated-cases/b4-budgeted-design.md`; tests
`tests/test_case_b4_budgeted_design.py`: 34 tests, OK. No MI fixture is added.
Findings: the flat minimum limits a golden-section search to about `4e-8` in `x`;
at L1 radii 0.4 and 0.8 the worst-case-mean design is identical (the mass transfer
is limited by the largest scenario); in problem S the population CVaR(0.9)
optimum has failure probability 0.0216, above 0.02, so its CVaR design is not
below the target even in the limit; batches of different sizes within a replicate
are nested. Four mutants (CVaR level 0.5 in the design search, a cost ratio without
`kappa`, the sign of the `x` term, a population CVaR level of 0.5) failed 1, 4, 6
and 3 tests. No defect found in existing code. Two-phase importance sampling is
deferred.

### m29: variance-reduced stochastic gradient (ADR-0437)

Module `numerics.optimize.stochastic.variance_reduced`; tests
`tests/test_variance_reduced.py`: 39 tests, OK. MR-10-02 stays `partial`:
implementation and accounting are verified, convergence guarantees are not
exercised. MI-47 and MI-48 pass through the finite-sum route
(`FixtureThroughFiniteSumTests`). Further fixtures: an exact `Fraction` ridge
optimum and box optimum, exact rational replays on recorded identifiers
(`ExactReplayTests`), a geometric envelope per epoch, an equal-budget comparison
with `sgd_minimize` (the ratio is asserted at 100), counted non-finite components,
and the memory of the SVRG pass measured by `tracemalloc` (13 kB against more than
640 kB for a list of gradients). Four mutants (the SAGA mean with the wrong sign,
the SAGA difference reversed, the SVRG correction with the wrong sign, a SAGA table
that stores the negated gradient) each failed tests; an option II index mutant
failed 2. The first version was written without the papers; the second pass read
both and restated the hypotheses in the module, the equation records and the ADR.
Open: the code checks none of the hypotheses of the theorems it cites.

### m30: covariance preconditioner and attached backward error (ADR-0438)

Module `numerics.linalg.covariance_preconditioner`; tests
`tests/test_covariance_preconditioner.py`: 26 tests, OK. MR-03-23 moves to
`verified` and MR-03-15 to `verified` for reporting on results. Fixtures: the
prior-preconditioned operator equals `I + C^(1/2)' J' R^-1 J C^(1/2)` in exact
`Fraction` matrices (also for a nonsymmetric factor `L`), conjugate gradients on
it ends in at most `rank(J) + 1` steps (exactly 3 `Fraction` steps for `n = 5`,
rank 2, against more for the plain Hessian), a positive semidefinite covariance is
refused, and the attached backward error equals an independent value (`||A||_2 =
(5 + sqrt 5)/2`, `Fraction` residual). Five mutants (`L` instead of `L'` on the way
back, `whiten` instead of `L`, `recover` with `L'`, an ignored `solution=`, an
`accepts` that ignores the status) failed 1 to 5 tests. The review added mutant
killers for the left form with `P = I` and `P = C^-1` and for the bound on the
number of distinct eigenvalues. Observation: `conjugate_gradient` with `initial`
equal to the solution can still report `residual_tolerance` after one step.

### m31: interior point on sparse and matrix-free linear algebra (ADR-0439)

Module `numerics.optimize.constrained.interior_point_sparse`; tests
`tests/test_interior_point_sparse.py`: 31 tests, OK. MI-23, MI-24, MI-25 and
MI-29 pass through the sparse route. Further fixtures: a sparse bounded QP with
`n = 10^4` and one with equalities at `n = 2000` (KKT recomputed from the point,
the dense guard on), an exact enumeration of the `3^6` active sets of a small
bounded QP in `Fraction`, a concave problem whose primal shift is recorded, and
the refusals of the matrix-free route (`unsupported` for `convex=False`,
`invalid_structure` for a false declaration). Three mutants (the sign of the
equality residual, the sign of the inequality multiplier term in the stationarity,
the dropped transposed Jacobian block) each failed tests. Findings: the sparse
route needs a positive definite primal block, so it shifts more than the dense
inertia test would; the symbolic phase of the LDL route is recomputed at each
factorization (the Cholesky route reuses `symbolic=`); the matrix-free route
stagnates on general inequality rows beyond small sizes (isotonic regression:
`n = 40` converges, `n = 100` and `n = 300` end in `stagnation`, while the sparse
route solves both). `no_dense_guard` only intercepts `materialize`, which the
module never calls, so the guard cannot fail here.

## Packages of wave 4

Each package ran its own test module. The counts below are from
`python -m unittest <module>` under Python 3.12.1 in this checkout, with
`PYTHONPATH="src;tests"`, after the packages were merged. Negative controls
(mutants) were applied to a copy of the code one at a time and restored; none is
in the repository. The wave changes existing code in two places (the Krylov
layer, ADR-0440, and the failure label of the interior-point and SQP methods,
ADR-0445) and adds one audit that changes no source (m40, ADR-0448). The
statuses of the fixture table do not change: MI-17 stays `partial` and every
other fixture was `pass` before the wave.

### m32: audit of the Krylov layer (ADR-0440)

Module `numerics.linalg.krylov`; tests `tests/test_krylov_audit.py`: 49 tests, OK. A
`residual_tolerance` stop of `conjugate_gradient`, `cgls`, `lsqr` and `lsmr` is
kept only when the recomputed residual is within ten times the threshold (with a
rounding floor), otherwise `true_residual_check`; the normal-residual stops are
recomputed only with `verify_normal_residual=True`; arithmetic breakdown of the
recurrence is `breakdown`, while a `ZeroDivisionError` or `OverflowError` from a
callback, operator or preconditioner propagates; text and complex input raise
`TypeError` in the seven solvers that share the input helper; `lanczos_eigenpairs`
and `randomized_svd` rescale operators outside `[1e-100, 1e100]`. One caller was
adapted (`inverse.maximum_likelihood_linear` accepts a `true_residual_check` stop
at `1e-8` of the right-hand side; its results are bit-identical to those before
the audit, and 4 of the 7 `poisson_image_benchmark` cases would otherwise have
reported `linear_solve_failed`). Rows: MR-03-10 and MR-03-11 `verified`
(MR-03-11 with pinned limits), MR-03-14 and MR-03-17 stay `partial`, MR-01-11
`partial`. One golden entry of `tests/test_trace_logdet.py` changed (the stop
reason `true_residual_check` and the flag `False`, every float and count
unchanged), because it pinned the defect of the first row of the ADR. Fixtures:
MI-07, MI-08, MI-10 and MI-11 gain tests from `test_krylov_audit`, and new
fixtures are the path-Laplacian spectrum, the loss of orthogonality and the ghost
Ritz values without reorthogonalization, the invariant-subspace breakdown, the
exact expectation and variance of one Hutchinson probe by enumeration of the
`2^n` sign vectors (a check of the identity the estimator rests on; the library
is exercised by the separate probe test), the randomized SVD with a known gap,
and a drifted recursive residual. Seven mutants (gate disabled, no
reorthogonalization, a biased probe, Lanczos values not scaled back, the sign of
`damp^2 x` in the recomputed normal residual, randomized-SVD values not scaled
back, the text check disabled) were killed. A differential run of the base and
the audited code over 360 solves gave 357 identical results; the other 3 are
conjugate gradient runs demoted to `true_residual_check`. The frozen
reference tests of the old routines pass unchanged, but they import the live
`_finish` and `_setup`, so they do not prove the equality by themselves. Open
findings are listed in the findings table.

### m33: Wasserstein distributionally robust expectation (ADR-0441)

Module `engineering.risk.measures.wasserstein_dro`; tests `tests/test_wasserstein_dro.py`: 21 tests,
OK. The worst-case expectation over a type-`p` ball around an empirical
distribution, with the worst-case mass on a finite candidate set, is an exact
transport linear program solved by a rational simplex method and certified by a
dual bound. Fixtures: `rho = 0` gives the empirical expectation, a radius at or
above saturation gives the maximum loss, the two-point case by hand (value
`15/2`, weights `(1/4, 3/4)`, multiplier 10), the order-2 hull case (values
`3/4`, `3`, `41/12`, `4`), an infeasible radius certified with `min_radius`,
monotonicity and concavity in the radius, agreement with the enumeration of all
bases (`n`, `m` in `{(2,3), (3,3)}`, 40 seeds, 160 radii) and with a
one-parameter Lagrangian minimum over its breakpoints (ties, zero weights,
orders 1 and 2, `n` up to 6, `m` up to 7), the exact dual certificate, the total
variation correspondence, and the exact transport distance of the worst-case law
(`stats.information.discrete_wasserstein`). The reported radii are the smallest
floats that reach the threshold (a review finding: the nearest-rounded radius
was often infeasible; `ReportedRadiusTests`). MR-11-08 stays `partial`. Five of
six mutants were killed; the reversed Bland tie-break survived, because the
optimum does not depend on the tie-break unless the simplex method cycles, and no
cycling instance was found: the anti-cycling property rests on Bland's theorem
(classical, not read), not on a test. One run with `n = m = 20` took 100 pivots
and 0.77 s, one run with `n = m = 10` 23 pivots (not a benchmark). A faster route
(sort the breakpoints of the one-parameter dual, since the problem has one
coupling row) was not implemented.

### m34: polar retraction and Riemannian L-BFGS (ADR-0442)

Modules `numerics.optimize.manifold.embedded` (polar retraction) and
`numerics.optimize.riemannian_lbfgs`; tests `tests/test_riemannian_lbfgs.py`: 27
tests, OK. Fixtures: the polar retraction is the closest orthonormal matrix
(Newton-Schulz polar iteration, Sylvester minors, sampled competitors), the
rotation block in closed form, the first and second order Taylor behaviour, equal
to the sphere retraction for `p = 1`, accuracy for long tangent steps; the
two-loop recursion against an explicit BFGS matrix in `Fraction`; memory pairs
tangent and admissible; the Rayleigh quotient of `diag(1, 2, 5)` and of the path
Laplacian, the Brockett cost on `St(8, 3)` with both retractions, and a
non-diagonal Brockett fixture with a natural curvature skip; a wrong-sign
transport that `check_vector_transport` flags. MR-09-02 stays `partial` (a
product with an SPD factor is refused), MR-09-03 moves to `verified` with the
limits stated in the row. Eight mutants were killed. Open: no curvature failure
occurs naturally on the diagonal fixtures, the drop path after a transport is
covered by mutants and a counting identity and not by an observed natural drop,
the method source (Huang, Gallivan and Absil, 2015) was not read, and the
equal-cost comparison with conjugate gradients asserts no winner.

### m35: adaptive-step ODE adjoint on a frozen mesh (ADR-0443)

Module `inverse.adjoint.adaptive`; tests `tests/test_adaptive_adjoint.py`: 37
tests, OK. Fixtures: the Butcher order conditions of both pairs against an
independent rooted-tree count to order 6, the linear ODE `x' = -theta x` against
the exact rational discrete map, an initial state that depends on the parameter,
the adjoint against forward sensitivity and a central difference, the checkpoint
counts of EQ-NUM-ODE-008, the frozen-versus-adaptive gap, a stiff-ish case that
rejects steps, and the provider protocol with the `ExactOnlyProvider` refusal.
MR-08-02 moves from `proposed` to `partial`; MR-07-10 stays `partial`. Open:
the gap of the frozen-mesh gradient to the adaptive map is reported and not
bounded (relative `1.6e-6` at `rtol = 1e-6` on the linear problem), events,
resets, differentiation of the controller, FSAL stage reuse in the work count,
optimal checkpoint schedules and a stiff implicit pair are not done.

### m36: Laplace posterior (ADR-0444)

Module `inverse.gaussian.laplace`; tests `tests/test_laplace_posterior.py`: 40
tests, OK. Fixtures: MI-41 (the covariance action `diag(4/5, 9/10)` in
`Fraction`, the goal variance `22/5`, low rank exact at the data dimension,
information gain `log(50)/2`), a sample-covariance band, a constructed spectrum
with the Loewner bound, non-diagonal and non-square prior factors against
`Fraction` covariances, `n = 10^4` through Sherman-Morrison with the dense guard
on, the nonlinear `G = m^2` against one-dimensional quadrature, and comparisons
with `laplace_fit`, `laplace_approximation`, `low_rank_posterior` and the goal
posterior covariance. MR-08-05 moves to `verified`, MR-08-08 to `verified`,
MR-08-07 stays `partial`. The low-rank routes delegate to
`inverse.low_rank_posterior` (a first version had copied it). Open: the Lanczos
route of `low_rank_posterior` can miss copies of a repeated eigenvalue (ADR-0362;
`K'K = diag(5, 5, 1)` with rank 2 returns `(5, 1)` with the requested rank, so
`truncation_coefficient` is `nan` off the dense route); importance sampling around
one mode of a multimodal posterior reports a healthy effective sample size with a
wrong answer, and infinite weight variance can make its standard error mislead.
Ten mutants were killed. Only the abstract of Spantini et al. (2015) was read.

### m37: filter line search and honest failure labels (ADR-0445)

Modules `numerics.optimize.constrained.filter_line_search`, `numerics.optimize.constrained.interior_point` and
`numerics.optimize.constrained.sqp`; tests `tests/test_filter_line_search.py`: 38 tests, OK.
Fixtures: MI-23 to MI-30 through the filter route against the closed forms and
the default route, the filter rules in `Fraction` (corners, domination,
switching, minimal step), restoration by hand steps, the failure labels (a
feasible circle is not called infeasible, a real infeasibility with evidence is
still suspected, a certified one is unchanged), the multiplier re-estimate by hand
values, and the default route pinned against the base tree. The three-variable
problem (objective `x1`, rows `x1^2 - x2 - 1 = 0` and `x1 - x3 - 1/2 = 0`,
bounds `x2, x3 >= 0`, start `(-2, 3, 1)`) is recalled from the literature and is
not verified against the paper: the tests use only what follows from its
statement (the feasible set is `x1 >= 1` and the KKT point `(1, 0, 1/2)` is exact),
and no claim depends on it being that example. MR-06-03 stays `partial`, MR-06-05
stays `verified`. The rules are not a reproduction of a published algorithm (the
sources were not read). Defects fixed in existing code are listed in the findings
table. Nine mutants were killed. Open: the default route does not move from the
stationary point of the violation `x = 0` of the feasible circle, and the probe
of a local minimizer has a coarse length; a 300-iteration stagnating run depends
on a power function in the barrier update, so only its status and wide bounds
are pinned, and the Linux check of that test was not run in this wave.

### m38: smoothed-aggregation algebraic multigrid (ADR-0446)

Module `numerics.linalg.amg`; tests `tests/test_amg.py`: 37 tests, OK (one skipped: the
128 x 128 table, which runs with `UNCERTIS_SLOW=1`). MR-03-22 moves to `verified`
for the scope stated in the row and MR-03-21 stays `partial`. Fixtures: the
symmetric and positive definite V-cycle (exact `L D L'` pivots and the inequality
`B <= A^-1`), counts of conjugate gradients at `32^2`, `64^2` and `128^2` against
Jacobi (margins on counts; the slow tier adds IC(0) and SSOR), the prolongator on
the constant vector in closed form, the two-level case by hand (`P' A P =
[[2/3, -2/9], [-2/9, 8/9]]`), no dense matrix beyond the coarsest level, and the
setup and application counts by an independent tally. Nine mutants were killed.
Review fixes: valid SPD M-matrices that were refused are built with a fallback
diagonal, a dropped Galerkin pair keeps the inverse bound, the SPD argument is
the structural identity `B = X_nu + H' P B_c P' H`, a stall is visible. Open: the
source paper was not read, the greedy aggregation depends on the node numbering,
the intermediate Galerkin matrices are not tested for positive definiteness
(only the coarsest is), one cycle costs several times an IC(0) or SSOR
application in pure Python and no time speedup is claimed.

### m39: verification helpers (ADR-0447)

Tool `tools/mutation_check.py`, module `core.resource_records`, helpers in
`tests/linalg_helpers.py`; tests `tests/test_verification_helpers.py`: 41 tests,
OK (2 skipped: the slow tier). Rows: MR-12-04, MR-12-05 and MR-12-07 move from
`proposed` to `partial`, each with its open part in the row. No MI fixture belongs
to this package. Tests: all four verdicts on a synthetic repository with known
behaviour, a failing baseline that makes every verdict `error`, a mutant path
outside the copy that is `invalid`, an all-skipped set that is `error`, an
expected-failure-only set and a warning test that are counted right, the tree
digest unchanged after a run, a deliberately stale toy cache that the helper
catches, a mutation that changes nothing that the helper refuses, the real caches
(evaluation context, orbit model), the linearity oracle
`u_(a,b) = a + (b - a) u_(0,1)` for `EllipticDiffusion1D`, positive and ordered RSS
that grows under a held 64 MiB allocation, and the record's fields, methods and
digest. The eight listed mutants (SAGA mean sign, SAGA stored gradient, SAGA
difference, SVRG correction, evaluation-context key change, orbit cache key, unknown
status mapping, L-BFGS two-loop sign) are all killed, and the slow tier runs the
whole list. Defects fixed in existing code, both found by the stale-cache check or
its review: `EllipticDiffusion1D` (cache keyed on `x` alone and a boundary term
computed once, so assigning `boundary` gave wrong values; `boundary` is now
validated and part of the key, and `cells`, `length`, `sensors` are read-only) and
`EllipticDiffusion2D` (seven attributes read-only). Both are in the findings table.
A `.pyc` is validated by size and whole-second modification time, so two same-size
versions of a file written within one second share stale bytecode; the runner
stamps each write with a distinct time. A subprocess start with a fresh bytecode
cache costs seconds, so the default run keeps one real mutant. Open: no
deterministic test of the modification-time stamp, no test of `main()` of the
tool, no unit test of the `getrusage` scaling, and the Linux reader of
`/proc/self/status` is tested on a mocked file only.

### m40: acceptance audit of seven existing routes (ADR-0448)

Tests only: `tests/test_math_infra_existing_routes.py`, 70 tests, OK; no source
change, no public name, no stability entry. Rows: MR-08-06 (scoped to four
Laplace routes; the row text named `stats.inference.laplace_fit`, which does not exist),
MR-08-09 (linear case), MR-10-01, MR-10-07 (verified together with the existing
exact tests; the new coverage tests alone are partial because the band detects a
miss probability above about 0.2), MR-11-05, MR-12-06 and MR-13-02 move from
`proposed` to `verified`, each with the scope written in its row. References are
independent: `Fraction` posteriors and evidence, an exact replay of Adam, exact
binomial bands, closed forms of the scenario bound at `d = 1, 2`, hand tables for
the performance profile, digests recomputed with `hashlib`. Nine mutants of
`src/` were killed; the new Laplace tests were not part of that run. Findings that
are not defects: the campaign record is a hash chain without an external anchor,
`scenario_sample_size(...).explicit_size` is about twice the exact size for small
`d`, and the confidence sequences were conservative on the two laws tested. The
test file imports helpers from other test modules and from `benchmarks`, so it
runs from a checkout.

### m41: regularized bilevel approximation and operator route (ADR-0449)

Module `numerics.implicit.kkt` (new experimental names, no change to the
certified route); tests `tests/test_solution_derivatives_operator.py`: 60 tests, OK
(about 17 s in this checkout). The 98 existing tests of `test_solution_derivatives` and
`test_nlp_solution_adapter` pass unchanged. No MI fixture belongs to this package.
Rows: MR-07-07 moves from `partial` to `verified`; MR-07-04 stays `partial` (no
inertia, no proof of nonsingularity on the operator route). The only additions to
`BilevelObjective` are the method `approximate` and a counter `regularized_solves`;
`__call__` is unchanged, and the old outputs were byte-identical on ten records in
an independent review. References: exact `Fraction` Tikhonov solves and closed
forms for the regularized part; the dense route, the `Fraction` oracle and a sparse
Cholesky reference with free-variable elimination for the operator part; an exact
reflector spectrum of order 40 for the probe bounds.

Review fixes, each with a test: the regularized map refuses records that are not
KKT points (it differentiated the MI-33 record `x = 0, nu = 0, theta = 5`); the
operator certificate says `nonsingularity` and gives no rank bound without a
witness; the probe uses `lanczos_eigenpairs`; the residual is divided by the scale
of each block; the MI-34 sentence is in three docstrings; the regularized solve
uses stacked QR (error 1e-3 became about 1e-10 at condition number 1e7 and
`alpha = 1e-16`); the row-local multiplier scale and the restart of a power
iteration from a start with a zero product. Seven mutants listed in the notes were
killed (one, the constraint-block `max` replaced by `min`, survived the first suite
and was killed after a test was added). Limits: the regularized direction can be
plainly wrong (MI-34: 0 against 1); the operator route proves no nonsingularity;
the default probe depth of 30 steps misses a duplicated active row at order 332
(about 100 steps find it there; 200 and 250 steps found it at orders 1102 and 3302
in an independent run); a miss at order 10^4 was not measured; the probe cost is
dominated by the pure-Python Jacobi solve of the tridiagonal matrix near 100 steps.
The residual test is a backward error, so an absolute error that is small against
`|J| |x|` passes (a test pins it).

### m42: campaign report and release dossier (ADR-0450)

Module `core.campaign_report` and the documents under
`docs/research/math-infrastructure-release/`; tests
`tests/test_campaign_report.py`: 67 tests, OK. No MI fixture belongs to this
package. Rows: MR-13-01 and MR-13-04 move to `verified`, MR-12-09 and MR-13-05 to
`partial`, each with its open part in the row. Tests: the stored cases B1 to B4
convert to valid reports and their sections equal the stored file read with
`json`, the source digest and the preregistration digest are recomputed with
`hashlib`, a changed, missing, unsupplied, late or stripped preregistration is
refused, every API name of the contract document resolves and seven behaviours
are checked (the solution of MI-07, a tangent, a constrained minimum), and the
checklist is backed line by line, with a negative check on a copy. Twelve mutants
were killed. Open: no reading of release-evidence or dataset manifests (a report
has no commit), `claims_statistical_target` is a declaration, the checklist
commands are not run by a test, and the benchmark scripts keep their own
preregistration fingerprints.

## Packages of wave 5

Each package ran its own test module. The counts below are from
`python -m pytest -q` under Python 3.12 in this checkout, with `PYTHONPATH=src`,
after the packages were merged. Negative controls (mutants) were applied to a
copy of the code one at a time and restored; none is in the repository. The wave
changes existing code in four places (the operator layer and the normal-residual
check of the Krylov results, ADR-0454; the product manifold, ADR-0458; the
simulator cache and the linear misfit cache of `inverse`, ADR-0459; the
interior-point method, ADR-0461) and adds tests only for the event routes (m51,
ADR-0462). The statuses of the fixture table do not change: MI-17 stays
`partial`. A tenth package (ADR-0463, release evidence) is not in this section.

### m43: Krylov solve results and the dtype rule (ADR-0454)

Modules `numerics.linalg.krylov` and `numerics.linalg.operators`; tests
`tests/test_krylov_results.py`: 22 tests, OK (38 sub-tests). Rows: MR-01-08,
MR-01-11 and MR-03-14 stay `partial`, each with a narrower open part. A new
dataclass field of `KrylovResult` changes three frozen golden digests, so the
scaled residuals and the product count are properties. Making `operators._vector`
refuse numeric text in applications breaks the reference copy of wave 5 (5,076
failing sub-tests) and the digest `foreign_bad_output`, so text is refused in the
three constructors only. Removing `"condition_limit"` from the converged reasons
breaks the golden `lsqr(..., condition_limit=2.0)`, so `converged` keeps its value
and `succeeded` is the honest flag; if the digest is ever regenerated, `converged`
should become `False` there. Two defects fixed in existing code, each with a
regression test: `verify_normal_residual=True` refused a true stop with an exactly
zero recursive normal residual (no rounding floor), and the constructors parsed text
and truncated NumPy complex values. After review: the relative norms return `nan`
instead of raising `IndexError` for `gmres` (empty normal-residual history), and
`DenseOperator` no longer consumes a generator twice. `gmres` and `minres_qlp` were
not edited and inherit the properties. For `lsqr` and `lsmr` the norm estimate in
the floor of the opt-in check can be about `k` times too large (lenient); for `cgls`
it is conservative.

### m44: sparse blocks, Laplacian modes and preconditioner counters (ADR-0455)

Module `numerics.linalg.preconditioners`; tests
`tests/test_sparse_blocks_preconditioners.py`: 23 tests, OK (63 sub-tests). Rows:
MR-02-05, MR-02-12 and MR-03-21 move to `verified`; MR-03-22 gets a pointer to
`IdentityPreconditioner`. MR-03-21 is verified with the sentence on how "fixed" is
met (stationary linear operators; the only flexible variant is `gmres(flexible=True)`).
No defect in `HStackOperator`, `ComposedOperator` or `sparse_poisson_2d` was found.
Review fixes: the module text says that a `minres`-type solver adds two probe
applications to the preconditioner's own counter (`n > 1` and `symmetry_tolerance`
not `None`), the counting-changes-nothing test covers all three preconditioners and
`minres_qlp`, and the size check uses `core._checks.integer_at_least` (ADR-0453).

### m45: streaming SAA means and checked SVRG and SAGA hypotheses (ADR-0456)

Modules `numerics.optimize.stochastic.sample_average` and `variance_reduced`; tests
`tests/test_stochastic_hypotheses.py`: 26 tests, OK (28 sub-tests). Rows: MR-10-04 and
MR-10-02 stay `partial`. The streaming accumulators are imported inside functions: a
module-level import closes a cycle at package initialization that the static
architecture test does not see. The hypotheses of the two theorems were read (the
signs of inequalities (5) and (6) of Johnson and Zhang were confirmed on the rendered
page, where (5) lacks a square that is read in); `gamma <= L` is the paper's own
assumption. Review fixes: `strict_positive_real` from `core._checks` (non-real input
raises `TypeError`), the SAGA step is compared within four units in the last place of
its target, and a declaration flag for the strong convexity of the components. No
existing value, count or default changed.

### m46: simplex projection and the Lipschitz form of Wasserstein DRO (ADR-0457)

Modules `engineering.risk.measures.wasserstein_dro` and `dro`; tests
`tests/test_dro_simplex_lipschitz.py`: 31 tests, OK. Row MR-11-08 stays `partial`.
The projection agrees with `stats.causal.project_to_simplex` to 1e-12 on 25 random
float vectors; it did not replace it (layering, speed, a file not owned). The Lipschitz
form is derived and proved in the ADR, and the published theorem was not read. The
seven mutants listed in the notes were killed (one, the l1 and linf checks swapped,
only after a test of the declared norm was added). Review fixes: `exact_fraction`
moved to `engineering.risk.measures._shared` (ADR-0453), the claims about random
losses and the doubling factor were narrowed to what the tests assert, and `Fraction`
inputs are annotated.

### m47: product manifolds with an SPD factor (ADR-0458)

Modules `numerics.optimize.manifold.embedded` and `spd`, with the helper use in
`first_order` and `trust_region`; tests `tests/test_product_spd_manifold.py`: 18 tests,
OK. Row MR-09-02 moves to `verified`. Two existing tests that asserted the refusal now
assert convergence on the same problems. A gap in the first version was found before release:
a factor with frame maps, no `riemannian_gradient` and a metric other than the dot
product, which the base refused, was given the plain tangent projection (a wrong-metric
gradient); `ProductManifold.riemannian_gradient` now refuses it, with a regression test,
and the Euclidean-metric mutant has an independent kill in the Hessian-spectrum test.
Open: no vector transport on the SPD factor, so no conjugate gradient or L-BFGS on such
a product.

### m48: verification helpers applied (ADR-0459)

Tools `tools/mutation_check.py` and `tools/benchmark_hot_paths.py`, module
`inverse.adjoint.ode`, and `inverse.linear.proximal`; tests
`tests/test_verification_m5.py`: 25 tests, 23 passed and 2 skipped (the slow tier).
Rows: MR-12-04, MR-12-05 and MR-12-07 stay `partial`, each with a narrower open part.
All 30 new mutants were killed and none survived. Defects fixed in existing code, each
with a regression test that fails on the base: the simulator cache key ignored the sign
of zero, `jvp` and `vjp` counted hits as executions, and (after review) the one-entry
cache of the linear misfit ignored a reassigned `data` or `operator`. The harness edit
is additive and `core.resource_records` is unchanged.

### m49: sample size rules for preregistration (ADR-0460)

Module `core.campaign_report` with `core._scalar.zero_failure_size`; tests
`tests/test_preregistration_rules.py`: 21 tests, OK. Row MR-12-09 stays `partial` (the
rules give precision, not power). `core` is layer 0 and may not import
`stats.inference`, so the proportion rule compares binomial tails itself and the tests
check it against the beta-quantile interval. After review, the zero-failure copy that
lacked the `2^53` early return was replaced by one shared function (ADR-0453), with a
test at violation levels 1e-17 and 1e-18, and the log-factorial table grows under a
lock.

### m50: variable scaling and a second-order correction in the interior point (ADR-0461)

Module `numerics.optimize.constrained.interior_point`; tests
`tests/test_interior_point_scaling_soc.py`: 23 tests, OK. Rows: MR-06-04 and MR-06-03
stay `partial`; MR-06-04 is not `verified` because the row asks for scaling inside the
solvers (SQP, the sparse and matrix-free routes and the filter route have none). The
default path gives identical results on 122 calls of the existing tests, and
`test_interior_point` passes with the correction forced on. Defects fixed before
release, after review: the rejected first trial was not counted when the corrected step
was accepted, a scaled `"converged"` stayed converged when the original residual could
not be evaluated, and an upgraded infeasibility certificate kept the scaled run's
message. The formulas of the correction are derived in the ADR; Nocedal and Wright
(section 15.6) and Waechter and Biegler were not read.

### m51: event sensitivity acceptance (ADR-0462)

Tests only: `tests/test_event_sensitivity_acceptance.py`, 27 tests, OK. Row MR-08-03
moves from `proposed` to `verified` (one event, fixed-step RK4); MR-08-02 stays
`partial`, with the events-and-resets part narrowed and the statement that they are
not wired into `inverse.Rk4ReducedFunctional`. The audit against document 08 found no
defect in `event_sensitivity`, `event_adjoint` or `event_reset`. After review the
decay test asserts the error ratios per halving (more than 4 for the locator and more
than 12 for the flow, from `0.05` to `0.0125`; the orders 3 and 4 are not asserted), a
touch step that does not divide the apex time was added, and `EventNotFoundError` is
exported from `numerics` (integration).

### m52: release evidence (ADR-0463)

Tests and tools only: `tests/test_release_evidence_m5.py`, 40 tests (29 by default, 11 in the slow tier), and
`tools/smoke_test_domains.py`. Row MR-13-05 stays `partial` (see the row). The handoff report
`docs/research/math-infrastructure-release/handoff-report.md` is a run record of commit `25052f56`; its `Refresh`
section lists the commands that replace it. Defects fixed before release, after review: G0 was reported
`passed` while its whole-suite line had not run to completion (a gate with an unrun line must now be `open`),
the quick benchmark rewrote two tracked files (it now writes to a temporary directory through `--json` and
`--report`), the wheel was built from the working tree instead of the commit, the bill-of-materials negative
control did not check the message, the member check missed test files and test directories inside the
package, and the report claimed a Python 3.11 build that ran on 3.12.1 only. The slow tier was not run again
after these fixes.

## Findings in existing code

| Where | Finding | State | Test or record |
|---|---|---|---|
| `inverse.benchmarks.orbit.TwoBodyRangeModel` | The cached linearization was keyed on the point only: after a change of `mu`, `stations`, `times` or `steps_per_interval` at the same point, `jvp` and `vjp` returned the old sensitivities while `value` followed the change | fixed (ADR-0393); the key holds the point, `mu`, the stations, the times and the steps per interval; unchanged inputs give bit-identical results | `test_benchmark_orbit.LinearizationCacheTest` (four subtests fail on the old code) |
| `engineering.reliability.normal_linear_chance_margin` | The margin took `Phi^-1(1 - eps)`: for `eps <= 2^-54` the call raised, up to about 1.7e-16 it returned `Phi^-1(2^-53)`, and at `eps = 1e-15` it was off by about 1.25e-5 relative | fixed (ADR-0392); it uses `-Phi^-1(eps)`; for ordinary `eps` the output changes by at most about 9e-14 absolute | `test_robust_counterparts.GaussianChanceMarginTests` |
| `engineering.reliability.minimize_constrained` | Finite-difference steps of each inner BFGS solve were scaled by the size of that solve's start; an outer iterate near zero collapsed the step, the inner solver stopped at once and the penalty grew without bound | worked around (ADR-0392): the optional keyword `typical_scale` is forwarded to the inner solver, the default `None` keeps the old behaviour, so a direct call without it can still collapse | `test_robust_counterparts.ScenarioMinimaxTests.test_typical_scale_option_prevents_the_collapsed_difference_step` |
| `numerics.optimize.unconstrained.trust_region._boundary_tau` | `b*b - 4*a*c` overflowed once the product of the direction norm and the radius exceeded about 1e154, which made the next `steihaug_cg` call raise `radius must be finite` | fixed (ADR-0388); a common power-of-two rescaling above 1e50; results below that are bit-identical | `test_operator_least_squares.TestTrustRegionBoundaryOverflow` |
| `engineering.reliability.success_run_sample_size` against `stats.inference.zero_failure_sample_size` | They agree for ordinary `eps` and differ for very small `eps`: at confidence 0.999999 and `eps = 1e-9` the first gives 13815510942 and the second 13815510552 (equal to an 80-digit decimal oracle). The first takes the reliability `1 - eps` as a float argument, and that float is not `1 - 1e-9` | open, not changed (ADR-0392): a limit of the argument interface, not an arithmetic error; the function is exact for the float it receives | `test_robust_counterparts.ZeroFailureTests.test_agreement_with_success_run_and_its_rounding_difference` |
| `tests/linalg_helpers.py`, `RemainderTable.window_slope` | It dropped NaN slopes silently; they appear where a remainder is exactly zero, so a window that is half exact zeros reported the slope of the other half | fixed (ADR-0426): a `RuntimeWarning` names the dropped indices, `strict=True` refuses, `window_report` returns the used and dropped indices; the value on a window without NaN is unchanged | `test_incomplete_factorization.WindowSlopeTests` |
| `numerics` derivative routes | A NaN-returning objective at a finite point is not refused: `gradient(lambda x: nan * x[0], [1.0])` returns `(nan,)`, and `jacobian`, `jacobian_vector_product`, `value_and_vjp` and `value_and_hvp` return NaN results without refusal. `residual_implicit_tangent` does refuse a NaN residual ("residual must be finite"). The NaN-callback part of MI-05 is covered for the Krylov routines and `adjoint_test`, not for these routes | open, pre-existing; the new `numerics.kkt_solution_map` refuses a NaN callback (`nonfinite`) | `test_solution_derivatives.RecordChecksTests.test_nan_gradient_is_refused_as_nonfinite` (new module only) |
| `numerics.linalg.minres` and the older Krylov routines (`krylov._CONVERGED_REASONS`: `conjugate_gradient`, `cgls`, `lsqr`, `lsmr`, `minres`) | A callback stop reported `converged = True` whatever the residual: `minres(sparse_poisson_1d(30), [1.0] * 30, callback=lambda k, x, r: k >= 2)` has a true residual above `0.5 sqrt(30)`. `gmres` did not do this | fixed (ADR-0426, a behaviour change): `"callback"` is removed from the converged reasons, so `converged = False`; `stop_reason`, `status` and `stopped_by_callback` are unchanged | `test_incomplete_factorization.CallbackConvergedTests`, `test_linalg_minres_preconditioned.CallbackStatusTests` |
| `numerics.optimize.solve_equality_qp` (`method="auto"`) | The Schur route was taken whenever a Cholesky factor of `H` existed, also for a numerically singular `H`: `H = [[2,-2,0],[-2,4,2],[0,2,2]]`, `A = [[0,3,-2],[2,-3,3],[0,0,-2]]`, `b = 0` gave status `stagnation` and a point with equality violation 0.244, while the only feasible point is `x = 0` | fixed (ADR-0420): the Schur route needs the smallest squared Cholesky pivot above `sqrt(eps)` times the largest, otherwise the KKT route is used (the reproducer now gives `x = 0`, `converged`); an explicit `method="schur"` is unchanged | no dedicated regression test; the reproducer is recorded in ADR-0420 and was run again for this ledger |
| `numerics.optimize.kkt_residual` (equality scale) | The scaled equality residual `//Ax - b// / max(//A// //x//, //Ax//, //b//)` is rounding noise for `b = 0` and `x` near `1e-16`, so a correct solution was `stagnation` (`H = I`, `q = (1, 3)`, `A = [[1,-1],[0,-1]]`, `b = 0`: scaled equality 0.5) | fixed (ADR-0420): the scale includes the unit-consistent length `//q// / //H//` times `//A//`; that problem is now `converged` | no dedicated regression test; the reproducer is recorded in ADR-0420 and was run again for this ledger |
| `numerics.optimize.manifold.first_order._gradient_of` (`riemannian_steepest_descent`, `riemannian_conjugate_gradient`, `check_gradient`) | It took `project_tangent` as the Riemannian gradient, which is wrong for a manifold whose metric is not the ambient one (SPD, `P sym(G) P`): a run reported `converged` at a true gradient norm 58 times the tolerance, and `check_gradient` flagged a correct gradient with relative error 8. On the two-matrix Karcher problem from `3I` it ended "converged" after 1637 iterations at a true norm of 5.8e-7, and from `diag(40, 0.05)` it stagnated at distance 34 | fixed (ADR-0425): `manifold.riemannian_gradient` is used when the manifold has it, else `project_tangent` as before; sphere, Stiefel, SO(3), Euclidean and their products are `repr`-identical before and after; a product with such a component is refused | `test_riemannian_spd_trust_region.RobustnessFixes.test_first_order_methods_use_the_riemannian_gradient_on_spd`, `test_check_gradient_accepts_the_exact_gradient_on_spd`, `test_first_order_results_are_unchanged_on_embedded_manifolds`, `test_first_order_methods_refuse_a_product_with_an_spd_block` |
| `numerics.optimize.manifold.first_order._tangent_basis` | The Gram-Schmidt threshold `1e-8` is absolute and finds no direction at `P = 1e9 I` of the SPD manifold, so the dense Hessian of `riemannian_hessian_eigenvalues` and of the escape test failed at that scale | fixed for the SPD manifold (ADR-0425): the manifold's own `tangent_basis` is used when it has one; the generic path and its absolute threshold are unchanged (a relative threshold was not added, to keep the edit minimal) | `test_riemannian_spd_trust_region.RobustnessFixes.test_tangent_basis_is_orthonormal_in_the_metric`, `test_escape_test_works_at_a_large_scale` |
| `numerics.residual_implicit_tangent` on the minimum-map residual `min(u, u - theta)` at `theta = 0` (an independent-review finding of ADR-0422) | It returns the tangent `-0.0` with `certified=True`: forward-mode differentiation follows the branch that Python's `min` picks at the tie, a silent one-sided value. The residual does encode complementarity here, unlike `u - theta` | open, pre-existing, outside the scope of ADR-0422 (`implicit_derivatives.py` not edited); the new `kkt_solution_map` refuses the same kink as `nondifferentiable` | none |
| `numerics.residual_implicit_tangent` on MI-33 with `F = u - theta` at `theta = 0` | It returns `du = 1.0`, the correct derivative of that smooth equation; the kink belongs to the complementarity of the inequality problem, which this residual does not encode | recorded, not a defect (ADR-0422, decision 6); `implicit_derivatives.py` not edited | `test_solution_derivatives.MI33BoundTests.test_existing_residual_route_differentiates_another_map` |
| `numerics.kkt_solution_map` (new module) | The condition estimate of the KKT matrix is a lower bound (a Hager-type estimator, classical, not read), not an upper bound; the default scales and thresholds of the active-set classification are conventions of this package | recorded, labelled in the certificate (`SolutionDerivativeCertificate`) and in ADR-0422 | `test_solution_derivatives.ConditionEstimateTests` |
| `numerics.optimize.minimize_interior_point` (new module), tiny objective | `min 1e-10 (x - 2)^2`, `x <= 1` from `x0 = -3` without `objective_scale` ends `converged` at `x = -3.45`, because the gradient (`1e-9`) is below the tolerance `1e-8` everywhere. A test that refused it would also refuse a problem that starts within the tolerance of its solution | open by design (ADR-0421): the result's `message` says that the stationarity test is vacuous and asks for `objective_scale`; with `objective_scale = 1e10` the method reaches `x = 1`. No automatic objective scaling | `test_interior_point.ReviewFixTests.test_objective_scale_scales_every_component` (the scaled run; the unscaled case is documented, not refused) |
| `numerics.linalg.symmetric_indefinite_factorization` (read for the interior point) | It raises `ValueError` for a matrix that is asymmetric beyond `1e-12` relative, so a caller must symmetrize a Hessian; the solver refuses an asymmetric Hessian first (`invalid_structure`) | recorded, not a defect | none |
| `numerics.linalg.analyze_equality_constraints` and exact certificates | Exact certificates need care with decimal data: `0.1` and `0.1 + 1 ulp` are not parallel, so `solve_convex_qp` reports `suspected_infeasible` for such rows; the analysis routine is tolerance-based | recorded (ADR-0420), unchanged | `test_qp_active_set.InfeasibleTests` |
| `engineering.reliability.normal_linear_chance_margin` and the specification | The library margin is the margin of `P(a'x <= b) >= 1 - eps` and is non-negative when feasible; the oracle of MI-54 uses the opposite sign (`a + b'mu + z sqrt(b'Sigma b)`, non-positive when feasible) | recorded, not a defect; the test maps one to the other with bound `-a` | `LibraryAgreementTest.test_mi_54_gaussian_chance_margin` |
| `numerics.kkt_solution_map` (`numerics.implicit.kkt`), relative stationarity test | The relative stationarity ratio (the largest entry of the stationarity residual over the larger of the constraint terms and the gradient) was evaluated even when both are at rounding-noise level, so a regular point with a tiny inactive inequality multiplier (`min (x - p)^2`, `x <= 1`, `p = 0.4`, multiplier `1.7e-12`, scaled stationarity `8.7e-6`) or a tiny equality multiplier (`lambda = 2 (p - 0.4)` at `p = 0.4` and `0.4 + 1e-9`) was refused | fixed (ADR-0429, section 6): the ratio is evaluated only above a noise floor of `1e-8` and the Newton-correction test decides below it; the 69 earlier tests pass unchanged | `test_solution_derivatives.ReviewRepairTests.test_noise_level_multiplier_does_not_fail_the_stationarity_test`, `test_nlp_solution_adapter.ReviewFixTests.test_tiny_equality_multiplier_is_regular` |
| `numerics.linalg.adjoint_test` (`numerics.linalg.operators`) | It divides by the scale only when the scale is positive and otherwise reports error 0, so a pair whose scale underflows or overflows, or a zero vector, passes vacuously. `numerics.dot_test` does not have the rule | open (ADR-0432), not edited | none |
| `numerics.optimize.minimize_interior_point` (`status` relabelling) | A run that ended in `max_iterations`, `stagnation`, `singular` or `nonfinite` was relabelled `suspected_infeasible` when the violation was stationary after a few Levenberg-Marquardt steps, without the extra requirement of the SQP review (no probed direction decreases the violation). `min x^2` subject to `1 - x^2 = 0` from `x = 0`, which is feasible, was called suspected infeasible after 1206 evaluations | fixed (ADR-0445): the label needs a violation that is stationary at a positive value and that no probed direction decreases, probed at the stationary point; that run now ends `max_iterations` (`stagnation` on the filter route). Over 90 default-route runs the iterates, step counts and multipliers are unchanged | `test_filter_line_search.FailureLabelTests`, `EvidencePointTests` |
| status literals of the whole source tree (`core.audit_status_strings`) | At the base commit of ADR-0432 the scan covered 932 files; 35 hold a string literal in the position of a status (253 occurrences), and 44 distinct literals are outside the vocabulary, for example `converged` next to `maximum iterations reached`, `overflow`, `non-finite value` and `singular derivative` (`engineering/aerospace/combustion_instability.py`), `ok`, `failed` and `not_converged` (`inverse/profile_extended.py`), `failed`, `nonfinite_loss`, `zero_acceptance` and `insufficient_acceptance` (`inverse/sbi_workflow.py`), `numerical_failure`, `timeout` and `impact` (`engineering/aerospace/entry.py`, `engineering/aerospace/reentry_casualty.py`), `aborted` and `budget-exceeded` (`workflow/study/_base.py`), `ambiguous`, `inconsistent`, `full_row_rank` and `redundant_consistent` (`numerics/linalg/kkt.py`, `numerics/optimize/convex/equality_qp.py`, `numerics/optimize/convex/inequality_qp.py`), and `iterative`, `minimum_norm` and `unique` (`inverse/linear_problem.py`). Some name a property of the data and not an outcome, and the scan cannot tell which. The `status` of `NLPResult` is assigned through variables, so the scan sees no literal there. In the merged tree of this wave the same scan covers 939 files, 42 of them with a status literal (320 occurrences), and the 44 outside literals are unchanged: the seven new modules use vocabulary literals only | open (ADR-0432): a list of findings, nothing migrated | `test_solver_status.AuditTests` (a pinned sample of 19 files and a scan of the whole tree) |
| `numerics.optimize.minimize_interior_point_sparse` (`route="matrix_free"`) | On general inequality rows beyond small sizes the route stagnates late: isotonic regression with `n - 1` two-entry rows converges at `n = 40` (12 steps, 734 Krylov iterations, error `1.9e-7` against the pool-adjacent-violators solution) but ends in `stagnation` at `n = 100` (3113 iterations) and `n = 300` (11051), with relative residuals `2.7e-7` and `4.4e-8`; the sparse route solves `n = 100` and `n = 300` (errors `2.2e-7`, `1.9e-7`) | open (ADR-0439): claims restricted to bound-constrained QPs and small problems with general rows | `test_interior_point_sparse` (the `n = 40` PAVA case; the stagnating sizes are documented, not run) |
| `numerics.linalg.minres_qlp` (no reorthogonalization, tolerance dependence) | The Lanczos process is not reorthogonalized, as in the paper. A few percent of mildly incompatible systems end `true_residual_check` with a correct iterate (10 of 600 in the mild battery, 2 of 2400 in the first, ADR-0430). At the default `tolerance = 1e-10` no wrong acceptance was seen; at `1e-8` an independent review saw 34 of 3000 systems accepted as `residual_tolerance` with an answer that is not the minimum-length solution (errors up to `6.5e6`, condition estimates `1e11` to `1e12`), because the vacuous scale of the recursive test, the tolerance times (the norm of `A` times the norm of `x`, plus the norm of `b`), grows with the tolerance | open (ADR-0430): the available guard is a smaller `max_condition`; the algorithm is unchanged | `test_minres_qlp.MildlyIncompatibleTests` (default tolerance only) |
| `numerics.optimize.constrained.sqp` and `numerics.optimize.constrained.interior_point` (duplicated private helpers) | `minimize_sqp` imports `_evaluate_all`, `_linear_certificate`, `_violation_evidence` (which uses `_violation_stationary_point` and `_no_probe_decreases`) and `_active_diagnostics` from the interior-point module, and a second solver (`interior_point_sparse`) needs the same evaluation helpers, so private functions are shared across modules | open: recommended to move them into `numerics.optimize.constrained.nlp` in a separate change, not made here | none |
| `numerics.optimize.constrained.nlp.NLPResult` against `SQPResult` | `NLPResult` carries barrier-only fields (slacks, barrier residual and parameter, dual resets, `BarrierRecord` history), so the SQP result repeats the KKT record in a separate class | recorded (ADR-0428): a common base class would remove the duplication | none |
| `numerics.optimize.solve_convex_qp` | It takes no warm start, so each SQP iteration solves its quadratic program and its phase I from scratch | recorded (ADR-0428), unchanged | none |
| `numerics.optimize.minimize_sqp` on the hyperbola `x y = 1` with the exact Hessian | From `(-6, 6)` and `(6, -6)` the run ends in `stagnation` after a convexification shift up to `8.2e3`; the eight seeded starts of the test converge | recorded, not investigated (ADR-0428) | `test_sqp.FixtureTests` (seeded starts) |
| `numerics.optimize.stochastic.sgd` family, `svrg_minimize` and `saga_minimize` | The cited convergence theorems were read, but the code checks none of their hypotheses and no test setting satisfies them; `converged` certifies a small gradient mapping at one point | open (ADR-0437): no rate is asserted | `test_variance_reduced.ToleranceTests` |
| `numerics.linalg.sparse_ldl_quasidefinite` (as used by `interior_point_sparse`) | It requires a positive definite primal block, so a problem that is positive definite only on the null space of the equality Jacobian is shifted more than the dense inertia test would require; it has no `symbolic=` argument, so the symbolic phase is repeated at each factorization | recorded (ADR-0439), unchanged | `test_interior_point_sparse.InertiaTests` |
| `benchmarks/case_b1_inverse_diffusion.py` (L-BFGS route) | L-BFGS on the reduced adjoint functional stops on its line search (full profile, gradient norm `6.4e-6`) or its resolution test (reduced profile) above its tolerance `1e-8`; the other routes reach `1.8e-8` and `1.6e-7`, and the three points agree to `2.2e-8` | open (ADR-0433): a finding of the study | `test_case_b1_inverse_diffusion.ReducedProfileTests` |
| `benchmarks/case_b2_elastic_bar.py` (weak activity, QP at a rounded point) | A bound that is active with a zero multiplier loses strict complementarity, so the design is accurate to `7.8e-6` and not `9.4e-10`; `solve_convex_qp` at the interior-point point of the no-slack case returns `infeasible_certified` because the point violates the volume row by rounding (at the exact point, `converged`) | recorded (ADR-0434): not solver defects | `test_case_b2_elastic_bar.InteriorPointTests` |
| `numerics.optimize.minimize_box_projected` (used in case B3) | It is a projected quasi-Newton method and not L-BFGS-B; it converged in every one of more than 360 fits within 300 evaluations; greedy goal-oriented sensor selection is not optimal against enumeration on a thinned candidate set; noise correlation is not studied | recorded (ADR-0435) | `test_case_b3_dynamic_calibration.DesignTests` |
| `numerics.linalg.conjugate_gradient`, `cgls`, `lsqr`, `lsmr` (success on the recursive residual) | A run stopped on `residual_tolerance` and reported success while the returned iterate had a true residual far above the threshold: `diag(i^5)`, `n = 40`, `b = 1`, `tolerance = 1e-15` (recursive `4.5e-15`, threshold `6.3e-15`, true `5.6e-13`), and every solver with an operator rounded to float32 at `1e-12` | fixed (ADR-0440, a behaviour change): the stop is kept only when the recomputed residual is within ten times the threshold or a rounding floor, otherwise `true_residual_check` (`converged=False`, `status="breakdown"`); counts unchanged. A differential run of 360 solves found 357 identical and 3 conjugate gradient runs demoted | `test_krylov_audit.TrueResidualGateTests.test_cg_recursive_residual_that_drifted_is_not_success`, `test_single_precision_operator_never_reports_a_false_success` |
| `numerics.linalg.lsqr`, `lsmr`, `cgls`, `conjugate_gradient` at extreme data or operator scales | `lsqr` and `lsmr` stopped with `converged=True` and a wrong solution for `b` scaled by `1e-200` (squares underflow); `lsqr` did the same at `1e+160` and `lsmr` raised `OverflowError` there; `conjugate_gradient` raised `ZeroDivisionError` when the squared residual underflowed; `cgls` declared `exact` (`x = 0`) when `A'r_0` underflowed | fixed (ADR-0440): own-arithmetic breakdown ends with `breakdown`, `conjugate_gradient(raise_on_breakdown=True)` raises `ValueError`, errors raised by a callback, operator or preconditioner propagate (every traceback frame must belong to the module), `cgls` tests `A'` on the unit residual | `test_krylov_audit.ZeroDenominatorTests.test_extreme_scales_end_without_exception_or_false_success`, `ReviewFixTests.test_own_arithmetic_breakdown_where_the_base_raised`, `test_cgls_underflowed_normal_residual_is_not_exact`, `test_user_arithmetic_errors_propagate` |
| `numerics.linalg.lanczos_eigenpairs`, `randomized_svd` at operator scale far from one | `lanczos_eigenpairs` returned wrong values silently at scale `1e-300` (`[3.71, 2.57, 2.20, 1.52]` for `[4, 3, 2, 1]`, `breakdown=False`) and raised `OverflowError` at `1e300`; `randomized_svd` returned singular values `0.0` at `1e-300` and `1e-200` and raised `ValueError` at `1e200` | fixed (ADR-0440): entries outside `[1e-100, 1e100]` are rescaled by a power of two (the exponent capped at 1023) and the values scaled back; inside the band bit-identical | `test_krylov_audit.LanczosAuditTests.test_operator_scale_far_from_one`, `RandomizedSvdAuditTests.test_scale_far_from_one`, `ReviewFixTests.test_top_binade_does_not_overflow_the_rescaling` |
| `numerics.linalg.krylov` input helper (`_setup`, seven solvers) | Text vectors (`["1", "2"]`, `"12"`) were read as numbers and the imaginary part of NumPy complex arrays was dropped with a warning | fixed (ADR-0440): `TypeError` for text and complex entries in `conjugate_gradient`, `cgls`, `lsqr`, `lsmr`, `gmres`, `minres` and `minres_qlp` (tested for the first four; the other three share the helper) | `test_krylov_audit.DtypeRuleTests` |
| `numerics.optimize.minimize_sqp` (evidence probe) | The probe of the violation ran at the last iterate while stationarity was decided at the end of the Levenberg-Marquardt steps, so genuine evidence of infeasibility was discarded and the message said the opposite (`min x^2` with `x + 1 <= 0` not declared linear and `x >= 0`) | fixed (ADR-0445): the shared helper probes the end point; over 108 runs 83 are identical and 25 differ only in status, stop reason, message and evaluation counts (stagnation or breakdown to `suspected_infeasible` with evidence); iterates, values and multipliers are unchanged | `test_filter_line_search.EvidencePointTests.test_genuine_infeasibility_is_suspected_on_every_route` |
| `numerics.linalg.lsqr` and `lsmr` (damping with a nonzero start) | With `initial` given and `damping > 0` they minimize `||b - A x||^2 + damp^2 ||x - x_0||^2` while the result fields are documented for `||x||`: `A = [[1,0],[0,2],[1,1]]`, `b = (1,2,4)`, `damp = 1`, `x_0 = (5,5)` stop on `normal_tolerance` at `(2.76, 1.71)` against the minimizer `(22/17, 19/17)` (`cgls` is right) | open (ADR-0440): frozen reference copies in `tests/test_hot_path_equivalence*.py` pin the behaviour; `verify_normal_residual=True` refuses the run | `test_krylov_audit.TrueResidualGateTests.test_damping_with_a_nonzero_start_is_caught_by_the_normal_check` (pins both facts) |
| `numerics.linalg.cgls`, `lsqr`, `lsmr` (default normal-residual stops) and `condition_limit` | A `normal_tolerance` stop is not recomputed by default (the counts are frozen), and `converged=True` is kept for `stop_reason == "condition_limit"` (`status` is `singular`) | open (ADR-0440): `verify_normal_residual=True` recomputes the stop at the cost of one forward and one transpose product; an extreme-scale differential run still found 38 runs that report `converged` with a wrong answer (21 `condition_limit`, 17 unverified `normal_tolerance`) | `test_krylov_audit.TrueResidualGateTests.test_condition_limit_status_is_singular_not_converged` |
| `numerics.linalg.lsmr` condition estimate and `cgls` at operator scale far from one | The running maximum of the `lsmr` condition estimate includes the dummy initial `rhobar = 1`, so `A = 1e-3 [[4,1],[1,3]]` reports `415.7` where the unscaled matrix gives `1.90`, and `A = 1e-30 [[4,1],[1,3]]` stops on `condition_limit` at a wrong solution; `cgls` ends with `breakdown` beyond an operator scale of about `1e-30` to `1e30` (it squares `||A p||`) | open (ADR-0440): the frozen references compare the field, so it was not changed | none |
| `numerics.linalg.power_iteration`, `lanczos_eigenpairs`, `hutchinson_trace` | `power_iteration(...).converged` means the relative change fell below the tolerance, not that the estimate is accurate (`sigma_2/sigma_1 = 0.99999` stops after 5 steps with error `5.7e-7` against `1e-8`), and operator scales below about `1e-154` underflow `A'A v`; `lanczos_eigenpairs.breakdown` flags only an invariant subspace met before the last requested step; `hutchinson_trace` raises `OverflowError` from the module's own frames at operator scale of about `1e155` and above (the same at the base) | open (ADR-0440): the frozen digests compare these fields | `test_krylov_audit.PowerIterationAuditTests.test_converged_means_small_change_not_small_error` |
| `numerics.linalg.operators._vector` and the frozen hot-path tests | `_vector` still accepts text and truncates NumPy complex values (the guard of ADR-0440 sits in the solvers' input helper); the frozen reference tests of the Krylov routines import the live `_finish` and `_setup`, so they do not prove by themselves that a change is bit-identical (a differential run against the base source was used); a C callback without a Python frame cannot be told from the solver's own arithmetic | open (ADR-0440): another module; the differential evidence is in the ADR | none |
| `engineering.risk.measures.wasserstein_dro` (simplex tie-break and reach) | The reversed Bland tie-break is not caught by any test: the optimum does not depend on the tie-break unless the method cycles, and no cycling instance was found for either rule, so the anti-cycling property rests on Bland's theorem (classical, not read). The exact tableau is dense: `n = m = 10` took 23 pivots and 0.04 s, `n = m = 20` took 100 pivots and 0.77 s (one run each, not a benchmark); the default guard is `n * m <= 2500` | open (ADR-0441): the problem has one coupling row, so sorting the breakpoints of the one-parameter dual would scale to large supports, but it needs an exact or carefully rounded breakpoint search | `test_wasserstein_dro.IndependentRouteTests` (the survivor is not killed by it) |
| `numerics.optimize.riemannian_lbfgs` (curvature and source) | No natural curvature failure occurs on the diagonal fixtures (`pairs_skipped = pairs_dropped = 0`), the drop path after a transport is covered by mutants and a counting identity only, the method source (Huang, Gallivan and Absil 2015) was not read, and the projection transport is not an isometry | open (ADR-0442): one non-diagonal fixture skips a pair naturally with both retractions | `test_riemannian_lbfgs.ComparisonTests` |
| `inverse.adaptive_adjoint_gradient` (gap to the adaptive map) | The gradient is that of the frozen accepted mesh; its gap to a central difference of the adaptive map is reported and not bounded (`5.1e-2` at `rtol = 1e-2` on `x' = -2x`, about `1.6e-6` relative at `rtol = 1e-6`), and the adaptive map jumps where the step count changes | open (ADR-0443): labelled in `result.meaning`, measured by `frozen_vs_adaptive_gap`; `exact=False` on the provider | `test_adaptive_adjoint.FrozenVersusAdaptiveTests` |
| `inverse.low_rank_posterior` (`method="lanczos"`) and `low_rank_laplace_posterior` | The Lanczos route can miss copies of a repeated eigenvalue and the rank may stay as requested (`K'K = diag(5, 5, 1)` with rank 2 returns `(5, 1)`, covariance excess above `0.78`), so the truncation coefficient is `nan` off the dense route; importance sampling around one mode of a multimodal posterior reports a healthy effective sample size with a wrong answer (`G(m) = m^2`, `y = 4`: `E[m]` estimated `1.91`, true `0`) and infinite weight variance can make the delta-method standard error mislead | open (ADR-0362, ADR-0444): documented, not changed | `test_laplace_posterior.LowRankTests`, `ImportanceCorrectionTests` |
| `numerics.optimize.minimize_interior_point` (start at a stationary point of the violation) | From `x = 0` of the feasible circle (`min x^2` subject to `1 - x^2 = 0`) the default iteration does not move for 200 iterations and ends `max_iterations`, and the filter route ends `stagnation` through a failed restoration, although the problem is solvable from `x = 1e-9`. The probe of a local minimizer has the length `1e-3 (1 + ||x||_inf)` and misjudges a point farther than half of it from the stationary point; `interior_point_sparse` has no filter | open (ADR-0445): outside the scope of the package | `test_filter_line_search.FailureLabelTests`, `EvidencePointTests` |
| `numerics.linalg.smoothed_aggregation_amg` (positive definiteness and cost) | Only the coarsest matrix is tested for positive definiteness: an indefinite matrix with a positive diagonal is declared SPD and gives an operator that is SPD but extremely ill-conditioned, or fails in the coarsest Cholesky factor; the aggregation depends on the node numbering; the pure-Python cost of one V-cycle is several times that of an IC(0) or SSOR application | open (ADR-0446): no time speedup is claimed; elasticity, block and convection-dominated problems are not covered | `test_amg.SymmetricPositiveDefiniteTests`, `IterationCountTests` |
| `workflow.ExperimentCampaign` (hash chain) | The record is a hash chain without an external anchor: an author who recomputes every event, head and evidence hash and leaves the inputs that the replay re-derives untouched produces a record that loads; editing a raw data file fails even with every chain hash repaired | recorded, not a defect (ADR-0448): keep `head_sha256` outside the record when tamper evidence matters | `test_math_infra_existing_routes.CampaignLedgerTests.test_a_fully_rechained_edit_is_accepted_but_changes_the_head` |
| `engineering.reliability.scenario_sample_size` (`explicit_size`) | The Chernoff-based explicit size is a sufficient size and not the smallest: 120 against the exact 59 at `d = 1`, `eps = beta = 0.05` | recorded, not a defect (ADR-0448): use `.size` | `test_math_infra_existing_routes.ScenarioApproachTests` |
| `core.campaign_report` (declarations and gaps) | `claims_statistical_target` is a declaration; the library does not know a study that states a coverage and leaves it false; a report holds no commit and no digests of release-evidence or dataset manifests; the benchmark calibration scripts keep their own preregistration fingerprints (bare hexadecimal digests), against `sha256:` over canonical JSON here, so two conventions exist; `CampaignLedger` and the checklist test check structure and existence, not that commands pass | open (ADR-0450) | `test_campaign_report.PreregistrationTests`, `ReleaseChecklistTests` |
| `inverse.EllipticDiffusion1D` (`boundary`, cache) | The cached evaluation was keyed on `x` alone and the boundary term of the sensor readings (non-zero for a sensor in the first or last half-cell, for example 0.05 on four cells) was computed once at construction, so after assigning `boundary` the values were wrong with or without a warm cache and `system` and `state` could disagree; `cells`, `length` and `sensors` were assignable although their derived data are built at construction | fixed (ADR-0447): `boundary` is a validated property that is part of the cache key, the term is computed at each call, and the other three are read-only (`AttributeError`); results for an unchanged boundary are bitwise equal on 900 random cases | `test_verification_helpers.EllipticDiffusionBoundaryTests`, `RealCacheTests` |
| `inverse.EllipticDiffusion2D` (cache and attributes) | The cache was keyed on `x` only and `nx`, `ny`, `lengths`, `sensors`, `average_radius`, `solver` and `tolerance` were assignable: after a warm call, changing `solver` made `jvp` fail, changing `tolerance` returned the old state, and assigning `sensors`, `lengths` or `average_radius` gave wrong readings even before the first call | fixed (ADR-0447): the seven attributes are read-only (`AttributeError`); results for unchanged attributes are bitwise equal on 57 cases | `test_verification_helpers.EllipticDiffusion2DAttributeTests` |
| `inverse.adjoint.ode.SimulatorAdapter` (cache key and counts) | The cache key held floats, and `0.0 == -0.0`, so a request at `-0.0` was answered with the result stored for `0.0` (`copysign(1.0, x)` returned `1.0` instead of `-1.0`); `jvp` and `vjp` counted a cache hit as an execution (two identical requests ran each callable once and counted two) | fixed (ADR-0459): the key is the `float.hex` of each entry and the counts are taken where the callable runs | `test_verification_m5.SimulatorAdapterStaleCacheTests` |
| `inverse.linear.proximal._Misfit` (cache) | The one-entry cache was keyed on the point only while `data` and `operator` are public attributes: assigning either after a call returned the old residual. Latent: nothing in the repository assigns them | fixed (ADR-0459): the entry holds `data` and `operator` and is used only while both are the same objects; an in-place change of a mutable `data` stays outside the key | `test_verification_m5.ProximalMisfitCacheTests` |
| `tools/mutation_check.py` and `core.resource_records` (test gaps) | The modification-time stamp of the runner has no deterministic test, `main()` has no test, the `getrusage` scaling of `_rss_posix_peak` (macOS against Linux) has no unit test, and the process RSS is a whole-process, page-granular number: freed memory may stay resident and the peak never decreases | open (ADR-0447) | none |
| `numerics.regularized_kkt_solution_map` (silent error) | Where the certified route refuses, the regularized direction can be wrong by the size of the derivative with `solve_status == "converged"`: MI-34 (`f = (x - theta)^4`) returns 0 against the true derivative 1 | recorded, not a defect (ADR-0449); in the docstrings of `approximate`, `regularized_kkt_solution_map` and `RegularizedKKTMap` | `test_solution_derivatives_operator.RegularizedDegenerateTests.test_singular_quartic_exists_but_can_be_wrong` |
| `numerics.regularized_kkt_solution_map` (O1, record test) | The row-local multiplier limit takes the unweighted maximum of the coordinate sizes over the support of the row, so a row with a small entry in a stiff coordinate inherits that size. The weakly active row `g = -x1 - eps (x2 - 1)` with `H = diag(1, 1e8)`, record `x = (0, 1)`, `nu = 0` and gradient `-0.5` (not a KKT point) is accepted with the `"active"` policy and ridge `1e-12`, for `eps` from `1e-300` to `1e-3`; ridge `1e-6` and the `"inactive"` policy refuse it. It needs a weakly active row with a zero multiplier and no nonzero constraint term | open (ADR-0449): the fix is a weighted minimum, `tol * min_i size_i / |J_ji|`, or a componentwise stationarity test; the output is opt-in and labelled uncertified | none |
| `numerics.operator_kkt_solution_map` (probe depth) | The default 30 probe steps miss a duplicated active row at order 332: `sigma_min_upper` 0.066 at 30 steps, 3e-5 at 60, 6e-11 at 100. The route then returns `"converged"` with `nonsingularity == "not established"`, `dx` right and the multiplier derivatives of the copies one member of a family. A miss at order 10^4 is expected and was not measured | open (ADR-0449): documented, the certificate does not claim nonsingularity; `max_condition` and a larger `probe_steps` are the controls | `test_solution_derivatives_operator.OperatorDependentRowsTests` |
| `tests/test_solution_derivatives_operator.py` (cancelling start) | `test_opaque_jacobian_with_a_cancelling_start_vector_converges` copies the draw order of the builder and does not assert that the zero branch was reached; if the order changes it becomes a plain opaque-Jacobian test and still passes | open (ADR-0449): a spy on the estimate that asserts a restart would pin it | `test_solution_derivatives_operator.OperatorParityTests` |
| `numerics.linalg.cgls`, `lsqr`, `lsmr` (`verify_normal_residual`) | The recomputed normal residual had no rounding floor, so a true stop with an exactly zero recursive normal residual and `normal_tolerance=0` was refused with `"true_residual_check"` (recomputed value about 1.2e-16 against a zero threshold) | fixed (ADR-0454): the check has the rounding floor of the residual gate | `test_krylov_results.NormalStopTests.test_rounding_floor_keeps_a_zero_threshold_stop` |
| `numerics.linalg.operators` (`DenseOperator`, `DiagonalOperator`, `Convolution1DOperator`, `_vector`) | Numeric text was parsed (`DiagonalOperator(["1", "2"])` was accepted) and a NumPy complex array was truncated to its real part with a warning | fixed (ADR-0454): `TypeError` for both in the constructors, and for complex numbers in `_vector`; an operator application still converts numeric text because frozen reference tests pin it | `test_krylov_results.OperatorDtypeRuleTests` |
| `numerics.linalg.lsqr` (`condition_limit`) | The stop reports `converged=True` with `status` `singular`, which breaks the rule that a failed state never maps to success | recorded, kept (ADR-0454): the frozen golden digest of `lsqr(..., condition_limit=2.0)` contains `converged`; `succeeded` is `False` | `test_krylov_results.ScaledResultTests` |
| `stats.causal.project_to_simplex` and `engineering.risk.project_onto_simplex` | Two projections onto the simplex exist, a float routine with a unit sum and an exact one with a radius and a certificate | recorded, not a defect (ADR-0457): they agree to 1e-12 on 25 random float vectors; one definition would cross layers or cost speed | `test_dro_simplex_lipschitz.SimplexIndependentRoutes` |
| `numerics.optimize.manifold.first_order._has_hidden_metric` (product with frame maps) | After products gained a gradient map, a factor with frame maps, no `riemannian_gradient` and a metric other than the dot product (a line with metric `4uv`) was given the plain tangent projection: steepest descent hit `max_iterations` and the trust region reported `converged` with a wrong-metric gradient norm | fixed (ADR-0458): `ProductManifold.riemannian_gradient` refuses such a factor with `ValueError`; the tolerance is the `1e-8` of the trust region | `test_product_spd_manifold.FactorAgreement.test_framed_component_without_a_gradient_map_and_a_foreign_metric` |
| `core.campaign_report` (zero-failure size) | The first version of the rule copied `stats.inference.zero_failure_sample_size` without its `n >= 2^53` early return: at violation level 1e-17 it gave 299573227355398945 against a value ending in 976 | fixed (ADR-0460): one shared `core._scalar.zero_failure_size`; `stats.inference.zero_failure_sample_size` keeps its checks, messages and results | `test_preregistration_rules` (the two routes at 1e-17 and 1e-18) |
| `numerics.optimize.constrained.interior_point` (opt-in additions) | The first version did not count the rejected first trial when a corrected step was accepted, reported a scaled `converged` when the original residual could not be evaluated, and kept the scaled run's Farkas message after a verified upgrade | fixed (ADR-0461) before release | `test_interior_point_scaling_soc.MaratosTests`, `BoxScalingTests.test_unknown_original_residual_is_not_a_converged_result` |
| `inverse.Rk4ReducedFunctional` | Events and resets are not wired into the reduced functional (its docstring says so) | open (ADR-0462): the event routes are called directly | none |

Where the specification names a fixture without data (for example MI-11 and
MI-36), the oracle module fixes concrete data and derives the values; the data
are stated next to each fixture. The printed values were not all compared one by
one; no disagreement was noticed.
