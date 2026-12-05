# ADR-0386: KKT linear algebra and the equality-constrained quadratic program

- Status: Accepted (two new modules, meant to be experimental; no existing function changes)
- Date: 2026-12-04

## Context

The repository had no saddle-point machinery. A search of `src/`, `tests/` and
`docs/` for `SaddlePointOperator`, `solve_kkt`, `solve_equality_qp`,
`KKTResidual`, `KKTDiagnostics`, `ldl`, `inertia` and `Bunch` found nothing
outside the roadmap. The nearest code is
`inverse.equality_constrained_least_squares` (a null-space solve of a
least-squares objective with a `ConstrainedSolution` record; its KKT matrix
appears only in a test oracle), `numerics.linalg.minres` (indefinite systems, no
preconditioner argument), `numerics.linalg.block_jacobi_preconditioner` (for CG) and
`measurement.design.schur_complement_information` (a Schur complement of a Fisher matrix,
not reusable for KKT). The dense solves of `numerics/linalg/dense.py` (`cholesky`,
`cholesky_solve`, `solve_spd`, `lu_solve`) are reused; the operators of
`numerics/linalg/operators.py` (`OperatorBase`, `DenseOperator`, `ComposedOperator`,
`TransposedOperator`, `CountingOperator`, `materialize`, `adjoint_test`) and the
Householder QR are reused; `minres` is called as it is.

No source on symmetric indefinite factorizations or on quadratic programming
was read in this work. The Bunch-Kaufman pivoting rule and its constant
`(1 + sqrt 17) / 8` are classical and were not read; the block elimination,
the sign of the determinant of a 2x2 pivot, the inertia of a KKT matrix, the
inconsistency certificate and the split preconditioning are derived below. No
new bibliography key is added; the equation records cite
`REF-GOLUB-VANLOAN-2013` and `REF-NOCEDAL-WRIGHT-2006` only as general
references and say "classical, not read" where that is the case.

## Decision

Two new modules; fixtures are named `MI-18`, `MI-20`, `MI-21` and `MI-22` (the
roadmap's M18, M20, M21 and M22; `M01` to `M23` already name measurement
benchmark rows).

`uncertis.numerics.linalg.kkt` (experimental):

1. `symmetric_indefinite_factorization(matrix)` returns
   `SymmetricIndefiniteFactorization` with `P (S A S) P' = L D L'`, unit lower
   `L`, block diagonal `D` with 1x1 and 2x2 blocks, the inertia
   `(positive, negative, zero)`, the number of 2x2 pivots, the number of zero
   pivots, the size dropped, the growth and `solve`. `S` is a diagonal of
   powers of two (six symmetric sweeps of a Ruiz-type iteration started from the
   global scale, classical, not read; the loop behaves as a geometric-mean
   equilibration and is not claimed to converge to a fixed point) so the drop
   threshold is meaningful for badly scaled rows; it is a congruence, so the
   inertia of `S A S` is that of `A` in exact arithmetic.
   `solve_symmetric_indefinite` adds iterative refinement and the normwise
   backward error of the original matrix. A column whose reduced entries are
   all below `8 n 2^-52` times the largest entry of the reduced matrices times
   the largest multiplier so far (a growth-aware threshold) is dropped, counted
   as a zero eigenvalue and its size reported; the solve then refuses, as it
   refuses a solution with an explosive norm (`NumericallySingularError`, a
   `ValueError`). `inertia_reliable` is false when an accepted pivot is within
   a factor `1e3` of the threshold; the inertia of a numerically singular
   matrix describes the stored data, not a nearby exact matrix. Nothing is
   shifted silently.
2. `SaddlePointOperator(H, A, primal_shift, dual_shift)`: the operator
   `[H + delta I, A'; A, -gamma I]` with `matvec` and `rmatvec` (equal, the
   matrix is symmetric), built from operators, never materialised.
   `SchurComplementOperator(h_solve, A)`: `S = A H^-1 A' + gamma I` applied by
   one solve per product, with a solve counter; `dense_schur_complement` builds
   the small dense `S` from it through `materialize` (the only use of
   `materialize`, with its size limit). `assemble_kkt_matrix` builds the dense
   matrix.
3. `analyze_equality_constraints(A, b)`: numerical rank by Gaussian elimination
   with complete pivoting after every row is divided by its largest entry;
   pivot rows, redundant rows, a basis of the left null space, and for an
   inconsistent system a unit certificate `y` with `A'y ~ 0` and `b'y > 0`,
   tested against the original data with scale-free relations (cancellation
   in `A'y` against the size of its terms at `64 max(m, n) 2^-52`, `b'y`
   against the size of its terms, and a clear rank decision: leftover pivot at
   most one sixteenth of the rank tolerance); the margin is reported. A
   certificate that fails the test gives the status `ambiguous`, never
   `inconsistent`; data that cannot be told from rounding noise, such as
   `[[1, 1], [1, 1 + 2^-52]]`, stays ambiguous.
4. `solve_saddle_point_minres(saddle, rhs_primal, rhs_dual,
   half_preconditioner=None)`: `minres` as it is, on `T K T'` with an optional
   half preconditioner `T` (`T'T` is the inverse of an SPD preconditioner, for
   example block diagonal), and `z = T'w`. The accepted residual is the
   UNSCALED one of `K z = rhs`; `converged` needs both the MINRES stop and an
   unscaled relative residual within `residual_tolerance`.

`uncertis.numerics.optimize.convex.equality_qp` (experimental): `solve_equality_qp(H, q, A, b)`
with the routes `"kkt"` (the indefinite factorization, inertia reported),
`"schur"` (Cholesky of `H`, `S` from solves, `S lambda = -b - A H^-1 q`) and
`"nullspace"` (`x = x_p + Z w`, reduced system by the indefinite solver, so an
indefinite reduced Hessian is allowed); `"auto"` takes `"schur"` if `H + delta
I` has a Cholesky factor and `"kkt"` otherwise. `KKTResidual` /
`kkt_residual` report stationarity and equality violation, unscaled and scaled
by stated scales, the objective and the Lagrangian. `EqualityQPResult` extends
the repository's result conventions (`converged`, `stop_reason`, counts) with a
`status` from the roadmap's list: `converged`, `stagnation`, `singular`,
`unbounded_certified`, `infeasible_certified`, `suspected_infeasible`,
`unsupported`. Explicit regularization (`regularization`,
`dual_regularization`) is returned and the residual is that of the original
problem; a regularized solution that misses the tolerance is `stagnation`, not
converged. `constraint_scaling` divides each row by its largest entry and maps
the multipliers back; redundant consistent rows are refused or dropped as
asked, with a basis of the multiplier null space returned.

Sign convention: `L = f + lambda'(A x - b)`, so `H x + q + A'lambda = 0`.

### Derivations (derived here)

**D1. The block elimination.** One 1x1 step with pivot `d = a_kk` is the
rank-one update `a_ij <- a_ij - a_ik a_jk / d`. One 2x2 step with `E = [a b; b
c]` is `a_ij <- a_ij - [a_ik a_i(k+1)] E^-1 [a_jk a_j(k+1)]'` with `E^-1 = [c
-b; -b a] / (a c - b^2)`, which is `A = L D L'` with `D = diag(E, ...)`.
Sylvester's law (a congruence keeps the signs of the eigenvalues) gives the
inertia as the sum over the blocks.

**D2. A 2x2 pivot of the rule is indefinite.** The 2x2 pivot is taken when
`|a_kk| < alpha lambda`, `|a_kk| sigma < alpha lambda^2` and `|a_rr| < alpha
sigma`, with `|a_kr| = lambda <= sigma`. Then `|a_kk a_rr| < alpha lambda^2 /
sigma * alpha sigma = alpha^2 lambda^2 < lambda^2 = a_kr^2` (`alpha^2 =
0.41...`), so `det E = a_kk a_rr - a_kr^2 < 0`: one positive, one negative
eigenvalue, the count used in the code. The strict margin also makes `det E = 0`
unreachable in floating point.

**D3. Inertia of a KKT matrix.** Let `A` have full row rank `m`, `[Y Z]` an
orthogonal matrix with `range(Y) = range(A')` and `range(Z) = null(A)`. With
the unknowns ordered `(z, y, lambda)` the matrix `[H A'; A 0]` is congruent to
`[Z'HZ, Z'HY, 0; Y'HZ, Y'HY, (AY)'; 0, AY, 0]` (`A Z = 0`, `AY` square and
invertible). Write `B = [Y'HY, (AY)'; AY, 0]`. Its inverse has the form `[0,
(AY)^-1; (AY)^-T, *]`, whose upper-left block is zero, so the Schur complement
of `B` in the whole matrix is `Z'HZ - [Z'HY, 0] B^-1 [Y'HZ; 0] = Z'HZ`. The
inertia of `B` is `(m, m, 0)`: `B` is nonsingular (its inverse above) and the
`m`-dimensional subspace `{(0, lambda)}` is isotropic (`B` is zero on it), so a
positive definite subspace meets it only in `0`, giving at most `m` positive
and at most `m` negative eigenvalues, and all `2m` are nonzero. By the additivity of the
inertia over a Schur complement (classical, not read), `In(K) = (m, m, 0) +
In(Z'HZ)`. So `In(K) = (n, m, 0)` exactly when `Z'HZ` is positive definite, and
a KKT matrix with `m > 0` always has `m` negative eigenvalues: conjugate
gradients does not apply to it as a whole.

**D4. Certificate.** `A x = b` solvable implies `b'y = x'A'y = 0` for every `y`
with `A'y = 0`; so an exact `y` with `A'y = 0` and `b'y != 0` shows that the
system has no solution. A computed `y` satisfies the relations only up to
rounding, so the code calls a system inconsistent only when the test above is
conclusive, and the statement concerns the stored data. For `x = 1`,
`x = 2` (`A = (1, 1)'`, `b = (1, 2)`), `y = (1, -1)` gives `A'y = 0`, `b'y =
-1` (roadmap value, confirmed); the code returns the unit vector with
`b'y > 0`, `(-1, 1)/sqrt 2`, so `b'y = 1/sqrt 2`.

**D5. Row scaling and multipliers.** With `A_hat = T A`, `b_hat = T b`, the
stationarity `H x + q + A_hat' lambda_hat = 0` reads `H x + q + A'(T lambda_hat)
= 0`, so `lambda = T lambda_hat`; `x` is unchanged. Also `f*(b) = b^2 / (2 S)`
for `H = diag(2, 4)`, `A = (1, 1)`, `S = 3/4`: `f*(b) = 2 b^2 / 3`, `df*/db =
-lambda = 4` at `b = 3`.

**D6. Split preconditioning.** `K z = r` is equivalent to `(T K T') w = T r`,
`z = T'w`, for invertible `T`, and `T K T'` is symmetric if `K` is. The
residual of the transformed system is `T (r - K z)`, which can be small while
`r - K z` is not, hence the unscaled acceptance.

**D7. Null space and unboundedness.** If `A d = 0` and `d'Hd < 0` then `f(x + t d)
= f(x) + t (Hx + q)'d + t^2 d'Hd / 2 -> -infinity`, feasible for every `t`. The
direction returned is the eigenvector of the smallest eigenvalue of `Z'HZ`
(eigenvalues from the repository's Jacobi routine); `A d` and `d'Hd` are
evaluated on the original data and the direction is reported as a certificate
only if `A d` is small and `d'Hd < 0`, otherwise the status is `singular`.

## Consequences

- Fixtures (the roadmap's values were checked, none was wrong):
  MI-18 `x = (2, 1)`, `lambda = -4`, `f = 6` (also by exact `Fraction`
  elimination of the KKT matrix) on the `kkt`, `schur`, `nullspace` and `auto`
  routes; MI-20 certificate and nonunique multipliers; MI-21 with the free
  choice `q = (1, -2)` (the roadmap gives none): `x = (0, 1)`,
  `lambda = -1`, `f = -1`, KKT inertia `(2, 1, 0)`, the Schur route refused as
  `unsupported`, and without the constraint the negative curvature along `e1`
  certified; MI-22 is implemented as a manufactured chain system (a
  variable-coefficient tridiagonal `H` and a difference-type `A`), not a Stokes
  discretization.
- The classification of a 2x2 pivot, the inertia, the reconstruction and the
  solves were checked against exact arithmetic written in the test, not
  against the module.
- Scaling matters inside the factorization: before the power-of-two
  equilibration a KKT matrix with constraint rows scaled by `1e-6` lost a
  genuine pivot of size `5e-13` to the absolute drop threshold `2e-9` and was
  called singular; the equilibration removed that (a test keeps it).
- The first threshold, a fixed multiple of `n 2^-52 max|S A S|`, missed singular
  integer matrices of rank `n - 1` (26 of 1050 in a random check); the
  growth-aware threshold has no mismatch in 1050 integer singular matrices, 1200
  random symmetric matrices, 600 scaled congruences and 2160 scalar-scaled
  copies of the reviewer's script.
- The rank, redundancy and certificate decisions are tolerance based; the
  defaults are `max(m, n) 2^-52` (relative pivot) and `1e-9` (consistency in
  row-scaled units, relative to `||b||`, no absolute floor). They are
  arguments, not hidden. The KKT residual scales are `||H|| ||x||`, `||q||`,
  `||A|| ||lambda||` and `||A|| ||x||`, `||b||`.
- The null-space route reports the KKT inertia `(m, m, 0)` plus the reduced
  inertia; the Schur route reports `(n, m, 0)`.
- The routes are dense `O(n^3)` references for small problems. The
  matrix-free path is the saddle operator with `minres`; it needs an SPD
  preconditioner supplied by the caller (diagonal blocks in the tests).
- Not covered: sparse LDL^T, inequality QP (next wave), the GMRES route for a
  nonsymmetric elimination (another package), a SciPy or HiGHS comparison,
  exact `Fraction` multiplier recovery for rank-deficient systems beyond the
  basic solution, and a growth bound for the pivoting rule (the growth is
  reported, not bounded).

## Verification evidence

Commands run at the repository root (base 63c6e0a5) with `PYTHONPATH="src;tests"`.

- `python -m unittest tests.test_kkt_equality_qp`: 47 tests, OK in about 4 s
  under Python 3.12 and under the 3.11.15 interpreter.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py
  tests/test_oracle_registry.py tests/test_kkt_equality_qp.py -q -p no:cacheprovider`:
  130 passed, 7760 subtests passed (364 s).
- `ruff check` and `ruff format --check` on `numerics/linalg/kkt.py`, `numerics/optimize/convex/equality_qp.py`
  and the test file: clean; `mypy --strict` on the two modules: no issues.
- Factorization: for 420 random symmetric matrices of sizes 1 to 7 (small
  dyadic entries, half of them sparse, so zero and 2x2 pivots occur) `L D L'`
  equals `P (S A S) P'` to within `1e-12` in exact `Fraction` arithmetic and the
  inertia equals an inertia computed in the test by Lagrange congruence
  diagonalization; 231 solves of random nonsingular indefinite systems agree
  with an exact `Fraction` solution (relative `1e-9`, backward error below
  `1e-12`).
- MI-18: the exact elimination of the KKT matrix gives `x = (2, 1)`, `lambda =
  (-4)`; the four routes return them to `1e-13`, `f = 6` to `1e-12`, KKT
  inertia `(2, 1, 0)`. The opposite multiplier sign gives a stationarity
  residual of 8 (scaled 1). The finite difference of `f*(b)` over `2^-20` gives
  slope 4.0000 to four places. 60 random SPD problems with 1 to 4 constraints
  agree with the exact KKT solution on all three routes (`1e-8` relative).
- MI-20: `y = (1, -1)` verified exactly (`A'y = 0`, `b'y = -1`); the returned unit
  certificate has `b'y = 0.7071` and `||A'y|| <= 1e-15`; `x = 1`, `2x = 2` is
  refused (status `singular`, reason `redundant_constraints`) or solved by
  dropping a row with `lambda_1 + 2 lambda_2 = -1` along a null direction of
  `A'`; a zero row with nonzero right-hand side is inconsistent. Rows scaled by
  `(1e-6, 1e6, 1)` and `(1e6, 1e-6, 1e-6)` give the same rank and statuses.
- MI-21: `x = (0, 1)`, `lambda = -1`, `f = -1` by `kkt`, `nullspace` and `auto`
  (exact `Fraction` solve agrees); reduced Hessian eigenvalue 2; inertia
  `(2, 1, 0)`; `schur` returns `unsupported`; without the constraint status
  `unbounded_certified` with the direction `e1` and `d'Hd = -1`;
  `conjugate_gradient` on the whole KKT matrix with a right-hand side of negative
  first curvature stops with `breakdown`, `converged = False` (the existing
  behaviour, not changed here).
- Row scaling stress `(1e-6, 1e6)` on a 3x3 problem, three routes: `x` equals the
  exact solution to `1e-9`, `lambda_hat * scale` equals the exact multiplier to
  `1e-9`; the inverse mapping misses by more than 1; `constraint_scaling=True`
  gives the same multipliers by itself.
- MI-22 (n = 150, m = 50, `H` tridiagonal with diagonal entries 3, 43, 83, 123,
  163, `A` the first difference, right-hand side built by explicit loops from
  a manufactured `(x*, lambda*)`; `materialize` patched to fail, not called):
  unpreconditioned MINRES (tolerance `1e-12`) takes 248 iterations (254 products with
  `K`), unscaled relative residual `6.7e-14`; with the diagonal split
  preconditioner (`diag(H)^-1/2` and `(1/d_i + 1/d_(i+1))^-1/2` for the Schur
  block) 117 iterations (123 products), relative residual `2.5e-13`, error in
  `x` `1.1e-11` and in `lambda` `1.0e-10`. A wrong `rmatvec` of `A` makes `K`
  nonsymmetric and `minres` raises.
- Negative controls (variants kept out of the commit), failing tests out of 36:
  right-hand side sign of the KKT system 5; dual shift sign 1; pivot constant
  `alpha = 0` 3; inverse row-scaling map 3; sign in the Schur right-hand side 6;
  a 2x2 pivot counted as two positive eigenvalues 2; inconsistency detection
  disabled 4; Schur operator without the solve with `H` 7.
- `docs/api-reference.md`, `docs/api-signatures.json` regenerated; the equation
  registry gained EQ-LINALG-KKT-001 to 005 and EQ-OPT-QP-001; the math reference
  pages `index`, `numerics.linalg` and `numerics.optimize` were regenerated (the other pages
  differ only in line endings and were left alone).
