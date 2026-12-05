# ADR-0431: Nonsymmetric sparse LU and optional SciPy interoperability

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

The sparse direct factorizations of ADR-0427 handle symmetric matrices only
(positive definite Cholesky and quasi-definite LDL'). A nonsymmetric sparse
system (convection-diffusion, a Jacobian) has no direct solver in the
library, and no solve with the transpose `A' x = b`, which adjoint and
sensitivity computations need (ledger rows MR-02-14 and MR-02-07). The
specification asks for a factorization with a transposed solve, several
right sides, a refusal instead of a random regularization for a singular
matrix, and an optional SciPy path that is lazily imported, with the copy,
dtype and duplicate policies stated, never the oracle.

A search of `src/uncertis` for `lu`, `splu`, `sparse_lu` and `scipy` found no
sparse LU and no SciPy code outside the lazy NumPy backend. The dense
`numerics.linalg.lu` factorizations are not sparse and are not touched.

## Decision

1. **Module.** `uncertis.numerics.linalg.sparse_lu` (experimental in
   `MODULE_STABILITY`, exported from `uncertis.numerics.linalg`). The factorization
   function is named `sparse_lu_factor`, not `sparse_lu`, so that the package
   attribute `uncertis.numerics.linalg.sparse_lu` stays the module. Input is a square
   `CSRMatrix` or `CSCMatrix`; stored explicit zeros are ignored.
2. **Algorithm** (EQ-LINALG-SPLU-001). Left-looking LU in the form of Gilbert
   and Peierls (classical, not read in this work): column `j` of `A Q` is
   solved against the columns of `L` already known; the pattern of the
   solution is the reach of the pattern of the column in the graph of `L`,
   found by an iterative depth-first search (no recursion, so a chain of
   `10^4` columns is safe), and the numeric solve visits the reach in reverse
   postorder. `P A Q = L U` with `L` unit lower triangular. Work arrays are
   `O(n)` and reset only on the touched entries.
3. **Pivoting** (EQ-LINALG-SPLU-002). Threshold partial pivoting with
   `u = pivot_threshold` in `(0, 1]` (default `1`, classical partial
   pivoting): the diagonal candidate (row index equal to the original column
   index) is taken when `|x_d| >= u max |x|`, otherwise the largest candidate,
   the smallest row index on ties. Then `|L| <= 1/u`.
4. **Column ordering.** The orderings of `numerics.linalg.sparse_factorization`
   (`natural`, `rcm`, `min_degree`) are reused on the pattern of `A'A`
   (default) or `A + A'` (`ordering_pattern`), or a permutation is given.
   The pattern of `A'A` is safe for any row pivoting but squares the row
   counts (an arrow matrix gives a dense pattern); the test shows the arrow
   matrix with no fill under `A + A'` and with full fill under `A'A`.
5. **Singular matrices.** A column without a candidate, with
   `max |x| <= tau s_j` (`tau = pivot_tolerance`, default `1e-12`; `s_j` is the
   largest ORIGINAL entry of column `q_j` among the rows that are still
   candidates, so a row scaling cancels; for a column with no original entry on
   a candidate row, the largest original entry of the candidate rows, and
   failing that of the column) or with a nonfinite entry refuses the matrix: status `singular` or
   `nonfinite`, no factor, the failing column (position and original index),
   the largest candidate and the structural rank. The kind is `structural`
   when a maximum matching of the pattern is smaller than `n` (augmenting
   paths, iterative) and `numerical` otherwise. The matching is computed BEFORE
   the numeric phase, column by column in the order `q`: a structurally
   singular pattern is refused for every tolerance (with `tau = 0` a rounding
   residue used to pass as a pivot in 35 of 800 probe factorizations), with
   `failed_column` the first column that cannot be matched (for
   `[[1,1,1],[1,0,0],[1,0,0]]` in the natural order, column 2) and
   `failed_pivot = 0.0`. No diagonal is shifted and nothing is perturbed. `solve`,
   `solve_transpose`, `solve_many`, `lower` and `upper` then raise
   `SparseFactorizationError` (the class of ADR-0427 is reused for the same
   meaning).
6. **Solves** (EQ-LINALG-SPLU-003). `solve` (`A x = b`), `solve_transpose`
   (`A' x = b`, from `A' = Q U' L' P`) and `solve_many(columns,
   transpose=False)`, which solves the columns in the given order with the
   same factors (one factorization; a test counts one call of the numeric
   phase). A solution that is not finite raises.
7. **Reported quantities.** `nnz_a`, `nnz_l` (strictly lower, unit diagonal
   implicit), `nnz_u` (with the diagonal), `fill_in = nnz_l + nnz_u - nnz_a`,
   `fill_ratio`, `flops` counted in the numeric phase (a multiply-subtract
   counts 2, a division 1; derived here, EQ-LINALG-SPLU-001) and checked
   against an independent count from an exact LU, `solve_flops = 2 nnz_l +
   2 (nnz_u - n) + n`, `pivot_growth = max |x| / max |A|` over the computed
   columns (a lower bound of Wilkinson's growth factor: the intermediate
   Schur-complement entries of a left-looking method are not formed),
   `max_l`, `min_pivot_ratio`, the permutations and the number of diagonal and
   off-diagonal pivots. Entries that are exactly zero are not stored, so a
   cancellation lowers the stored count but not the operations counted.
8. **SciPy interoperability** (lazy `importlib.import_module`; importing the
   module imports neither SciPy nor NumPy, checked in a fresh interpreter).
   `to_scipy_csr(matrix, array=False)` always copies: `float64` values,
   `int32` indices (`int64` when `max(nnz, n) >= 2^31`), sorted unique
   indices, explicit zeros kept; `array=True` gives a `csr_array`.
   `from_scipy_sparse(obj, explicit_zeros="keep")` never modifies `obj`, reads
   `obj.tocoo()` in its order, sums repeated positions in that order (the
   `from_triplets` rule: a floating sum may depend on the order), accepts
   boolean, integer (each value exactly representable in `float64`) and
   floating dtypes of at most eight bytes, and keeps the explicit zeros that `obj.tocoo()` passes on (the DIA
   conversion drops stored zeros), and refuses complex dtypes,
   extended-precision dtypes wider than eight bytes, nonfinite data, objects
   that are not SciPy sparse and one-dimensional arrays. `scipy_splu_solve`
   solves with `scipy.sparse.linalg.splu` (including `trans="T"`) and turns
   SciPy's singular-matrix error into `SparseFactorizationError`; it is a
   comparator, and tests of it are skipped with a reason when SciPy is
   absent. `scipy_available()` uses `find_spec` and imports nothing.
9. **Not an oracle.** Every expected value in the tests comes from exact
   `Fraction` arithmetic, hand counts, closed forms or brute force written in
   the test; SciPy appears only as an extra comparison.
10. **References.** The algorithm of Gilbert and Peierls, threshold pivoting
    and the `A'A` fill bound (George and Ng) are classical and were not read
    in this work; they are named in plain text, without bibliography keys or
    page numbers. The operation count, the transposed solve and the
    permutation algebra are derived here.

## Consequences

- Measured at the repository root with the command below (one run on the
  development machine; no claim beyond these cases): the `n = 10^4` matrix
  `tridiag(-1.6, 2, -0.4)` factors with `ordering="min_degree"` on `A'A` in
  about 1.6 s and on `A + A'` in about 1.1 s, with `nnz(L) = 9999`,
  `nnz(U) = 19999` (fill-in 0 against the 29998 entries of `A`),
  `flops = 29997`, no off-diagonal pivot and pivot growth 1 for both
  patterns; the residuals of `A x = b` and `A' y = c` in the maximum norm are
  `3.6e-15` and `3.6e-15` (asserted below `4e-11`) and the error against the
  manufactured solution `2.9e-13` (asserted below `1e-9`); the stencil
  residuals are computed by a matrix-free loop in the test.
- Pure Python: a reference and an oracle, not a fast solver; no comparison of
  speed with SciPy is made. SciPy's `splu` is not matched in fill (SciPy
  uses COLAMD by default); a comparison of fill was not made.
- Not covered: supernodes, symbolic reuse for a second matrix of the same
  pattern (a refactorization repeats the reach), iterative refinement and a
  backward-error bound for the sparse factors, equilibration, an
  approximate-minimum-degree ordering of `A'A` without forming the pattern
  (the pattern of `A'A` is formed with cost `sum_i r_i^2` for rows with `r_i`
  entries), a determinant and an inertia.
- The relative pivot tolerance refuses a matrix whose pivot cancelled to
  `1e-12` of its column maximum; a caller who knows the matrix is that ill
  conditioned lowers `pivot_tolerance` and reads `min_pivot_ratio` and
  `pivot_growth`.

## Verification evidence

Commands run at the repository root (base 9c55d815) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_sparse_lu.py`: see the notes of the package for
  the counts under Python 3.12 and 3.11; the slow tier
  (`UNCERTIS_SLOW=1`, `n = 10^5`, natural order) is separate.
- Oracles in the tests (none imports the module): an exact Doolittle
  factorization of `P A Q` for the reported permutations (30 random matrices,
  factors, nonzero counts, fill and the flop count), an exact Gauss-Jordan
  solve of `A x = b` and `A' x = b`, the worked example of the specification
  (`A x = (0, 8, 11)`, `A' x = (18, 8, 5)`, solution `(1, 2, 3)`), hand
  counts (the example: `nnz(L) = 1`, `nnz(U) = 4`, 3 operations; the arrow
  matrix `(n-1)(n-2)` fill; a chain of 5001 columns with
  `nnz(L) = n - 1`, `nnz(U) = 2n - 1`), the closed form `2^(n-1)` of the
  classical growth example, a brute-force maximum matching, a matrix-free
  tridiagonal stencil for the residuals at `n = 10^4`, and orderings of
  patterns built by loops in the test.
- Negative controls (kept out of the commit): results in the package notes.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py` and `tests/test_oracle_registry.py`; `ruff
  check` and `ruff format --check` on the new files; `mypy --strict` on
  `sparse_lu.py`.
