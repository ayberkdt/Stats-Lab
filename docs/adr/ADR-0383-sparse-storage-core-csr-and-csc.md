# ADR-0383: Immutable CSR and CSC sparse matrices that are linear operators

- Status: Accepted (one new module, experimental; no existing function changes)
- Date: 2026-12-04

## Context

The linear-algebra layer has matrix-free operators (`LinearOperator` with
`matvec` and the Euclidean transpose `rmatvec`, `CountingOperator`,
`adjoint_test`, `materialize`) and Krylov solvers that accept them, but no
sparse storage. A search of `src/` and `tests/` for `COOBuilder`,
`from_triplets`, `CSRMatrix`, `CSCMatrix`, `indptr`, `csr_matrix` and `kron`
found no hit in `numerics.linalg` (the stencil operators `Convolution1DOperator`,
`FirstDifferenceOperator` and `GridGradientOperator` are matrix-free and do not
expose entries). A user who has the entries of a finite-difference or
finite-element matrix could only pass them as a dense row sequence, which costs
`O(m n)` memory and time.

The compressed row and column formats are classical; no source was read for
this work, so every statement below is either derived here or checked against
an independent computation (exact `Fraction` arithmetic, closed forms,
a dense reference built in the tests). No new bibliography key is added.

## Decision

`uncertis.numerics.linalg.sparse` (experimental, [EQ-LINALG-SPARSE-001] to
[EQ-LINALG-SPARSE-004]) adds, and exports from `uncertis.numerics.linalg`:

1. **Storage.** `CSRMatrix` and `CSCMatrix`: immutable (attribute assignment
   raises, the three arrays are tuples, `copy` and `pickle` work), canonical
   (`indptr` of length `m + 1` starting at 0, nondecreasing, ending at `nnz`;
   strictly increasing indices inside each row or column; finite values). The
   constructor refuses every violation with a message that names it. The
   classes satisfy `LinearOperator` (`shape`, `matvec`, `rmatvec`) and are not
   subclasses of `OperatorBase`, because `OperatorBase.transpose()` returns a
   `TransposedOperator` and here `transpose()` returns a matrix of the same
   format. Inputs and outputs of the products are validated like those of the
   other operators (finite, right length, an overflowing output refused).
2. **Triplet assembly.** `COOBuilder` (each triplet validated when added,
   `extend` all or none) and `from_triplets`. Canonicalization uses two stable
   counting sorts (by the minor index, then by the major index), which is a
   least-significant-digit radix sort: the lexicographic order on
   `(row, column)` with equal positions in input order, in `O(nnz + m + n)`
   instead of `O(nnz log nnz)`. Duplicates are summed left to right in input
   order (first value, then the others added one by one), so the result is the
   same on every Python version; a sum that overflows is refused. Explicit
   zeros: policy `keep` (default for triplets) stores a total equal to exactly
   `0.0`, `drop` removes it; `eliminate_zeros()` removes them afterwards. A
   small coefficient is never discarded. Indices are Python integers, so no
   index width limit exists beyond memory. `from_dense` (zeros dropped by
   default) and `to_csr` / `to_csc` convert.
3. **Products.** `matvec` and `rmatvec` cost `O(nnz + m + n)`. Every output
   component is a sequential sum in increasing order of the summed index,
   starting from `0.0` (no `sum()`: its algorithm changed in Python 3.12).
   Consequently `A.rmatvec(y)` equals `A.transpose().matvec(y)` bit for bit.
4. **Transpose.** `transpose()` and `to_csc()` / `to_csr()` use one counting
   pass over the indices, a prefix sum, and a placement visiting the entries in
   increasing major order, so every new slice comes out sorted: `O(nnz + m + n)`
   with no comparison sort. `CSR(A')` has the arrays of `CSC(A)`.
5. **Operations.** `diagonal` and `sparse_diagonal` (binary search per slice,
   length `min(m, n)`), `row_norms` and `column_norms` (1, 2 and infinity
   norms over the stored entries; the 2-norm uses `math.hypot`, which neither
   overflows nor underflows when the squares would), `scale`, `scale_rows`,
   `scale_columns` (structure kept), `shift_diagonal` (an explicit `A + sigma I`
   for a square matrix: a missing diagonal entry is inserted, unless
   `sigma = 0`), `submatrix(rows, columns)` (distinct indices, the requested
   order), `entry`, `to_triplets`, and `to_dense(*, max_entries)` whose limit
   is a required keyword. `sparse_add` (`alpha A + beta B`, one format) and
   `sparse_kron` are the assembly helpers; there is no sparse matrix-matrix
   product (out of scope; fill-in is not audited).
6. **Symmetry report.** `symmetry_report` / `sparse_symmetry_report` builds
   `A'` in `O(nnz + n)`, merges the matching slices and reports the stored
   pattern symmetry, the numerical gap `max |A_ij - A_ji|` (a position stored
   on one side only counts against zero), `max |A_ij|`, the relative gap, the
   first worst position and the verdict for a relative tolerance (default `0`:
   exact). It allocates no dense matrix. A rectangular matrix reports
   `square=False`.
7. **Assemblies for the fixtures.** `sparse_poisson_1d(n, scale=1.0)` is
   `scale tridiag(-1, 2, -1)` with `3 n - 2` entries; `sparse_poisson_2d(nx,
   ny=None)` is the Kronecker sum `I (x) T_nx + T_ny (x) I` (boundary values
   eliminated, unknown `ix + nx iy`) with `5 nx ny - 2 nx - 2 ny` entries;
   `assemble_bar_stiffness(num_nodes, elements, stiffness, fixed=())` adds
   `k_e [[1, -1], [-1, 1]]` per element, removes the rows and columns of the
   fixed nodes, and returns a `BarStiffness` with `free_nodes`,
   `fixed_nodes` and `rigid_modes`: the indicator vector of each connected
   group of free nodes that contains no fixed node. The null space of the
   reduced matrix is exactly the span of these vectors (derivation in
   [EQ-LINALG-SPARSE-004]: `x'Kx = sum_e k_e (x_a - x_b)^2` for `k_e > 0`), so
   a free-free bar is reported as singular and nothing is shifted. Also
   `sparse_identity` and `sparse_from_diagonal`.

Derivations of the Poisson spectrum, the Kronecker-sum spectrum, the entry
count and the null space are in the equation records (derived here).

## Consequences

- Sparse systems from assembly can be passed to `conjugate_gradient`, `minres`,
  `lsqr`, `lsmr`, `lanczos_eigenpairs`, `CountingOperator` and the stack
  classes without conversion. Block assembly is left to the existing
  `VStackOperator`, `HStackOperator` and `BlockDiagonalOperator`, which accept
  these matrices; the tests cover `VStackOperator` and `BlockDiagonalOperator`.
- Speed is that of pure Python: about 0.2 s for one product with
  `3 * 10^5` stored entries. No comparison with SciPy or any compiled library
  is made or claimed.
- Storage is tuples of Python `int` and `float` objects, about 240 bytes per
  row of the Poisson matrix (`structural_bytes` in the tests, which counts
  the cached small integers too). The ratio of the structural size at
  `n = 10^5` to that at `n = 10^4` is below 15 (the growth limit used for the check).
- The immutable classes cannot be updated in place; every operation returns a
  new matrix.
- Not covered: sparse direct factorization and incomplete preconditioners
  (next wave), sparse matrix-matrix products, an optional SciPy adapter and its
  copy and view contract, block assembly helpers beyond the existing
  operators, Matrix Market input, a `Fraction`-valued storage, and any
  measurement of resident set size (RSS; only structural size and the
  `tracemalloc` peak are measured). The
  nonsymmetric sparse factorization fixture (residuals for `A` and `A'`) belongs to the
  factorization package and is not implemented here.

## Verification evidence

Commands run at the repository root (base 63c6e0a5) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_linalg_sparse.py -q -p no:cacheprovider`:
  58 passed, 2 skipped (the slow tier), 35 subtests passed, 17 s on Windows
  Python 3.12. `python -m unittest test_linalg_sparse` under Python 3.11.15:
  60 tests, OK (2 skipped), 9.0 s. `UNCERTIS_SLOW=1 python -m pytest
  tests/test_linalg_sparse.py -k slow`: 2 passed, 34 s (the `n = 10^5` guard and the traced growth ratio).
- MI-06 (exact values): the six triplets give `indptr (0, 2, 3, 5)`,
  `indices (0, 2, 1, 0, 2)`, `data (3, -1, 4, 5, 2)`; `A x = (0, 8, 11)` and
  `A'x = (18, 8, 5)` for `x = (1, 2, 3)`; `lsqr` and an exact `Fraction`
  Gauss-Jordan elimination recover `x`. The rectangular `2 x 5` matrix with an
  empty row, zero stored entries, shapes with a zero dimension, duplicate
  cancellation under both zero policies, all 720 orders of the six triplets,
  negative and out-of-range indices, non-integer indices, infinities, NaN and
  `10**400`, malformed `indptr` (length, start, decrease, end), unsorted and
  repeated indices, overflow of a duplicate sum, and `transpose().transpose()`
  equal to the input (60 random shapes, both formats) are tests. 120 random
  integer matrices (duplicates included) agree with exact `Fraction` entries,
  products and transposes; the input triplets are compared before and after.
- Poisson: `nnz = 3 n - 2` for `n` in 1, 2, 3, 10, 1000, 100000; the matrix
  against an independently written stencil (exact on integer data); all
  10 eigenpairs for `n = 10` and six for `n = 1000` against the closed form
  (residual below `1e-13`, with the integer product `j k mod 2 (n + 1)` reduced
  before `math.sin`) and Rayleigh quotients within `1e-12`; a full Lanczos run
  for `n = 10` reproduces all 10 eigenvalues to `1e-8`.
- 2D: the Kronecker sum equals a grid stencil built by index arithmetic for four
  grids; `nnz = 5 nx ny - 2 nx - 2 ny` at `32^2` (4992), `128^2` (81408) and
  `256^2` (326656); separable sine modes of the `32 x 32` grid are eigenvectors
  with `lambda_j + lambda_k` (residual below `1e-13`).
- Solvers: `conjugate_gradient` (`n = 40`), `lsqr` and `lsmr` (nonsymmetric
  tridiagonal, `n = 25`, error below `1e-8` against a `Fraction` Thomas
  solve), `minres` (indefinite `T - 2 I`, `n = 20`), in both formats, with
  `materialize` and `to_dense` patched to raise.
- No-dense guard: at `n = 10^4` and `10^5` the build, five CG steps, `rmatvec`
  and `transpose` run with those patched to raise; the structural size is
  linear (about 240 bytes per row; ratio between the sizes below 15 and above
  5) and the `tracemalloc` peak at `n = 10^4` is below four copies of the
  stored arrays and below 1 percent of one dense matrix.
- Bar: the first node eliminated gives the dense `Fraction` assembly and a
  positive-definite matrix whose tip-load solution equals the series-spring
  sum; the free-free bar returns its rigid mode, `K r = 0` exactly on dyadic
  data, and a failing Cholesky; disconnected groups and an isolated node give
  one mode each; shuffling the elements, reversing their end nodes, or
  renumbering the nodes leaves the matrix unchanged (bit for bit on dyadic
  stiffness).
- Negative controls (mutants kept out of the commit): see the notes. A wrong
  sign of the scatter, overwriting instead of summing duplicates, a transpose
  that visits the rows in reverse, a shift that never inserts the diagonal, a
  wrong Kronecker stride, a Poisson diagonal of 3, a bar that keeps the fixed
  node and a column selection that ignores the requested order each make at
  least one test fail; a transpose action replaced by the forward action fails
  `adjoint_test` in `test_wrong_transpose_is_detected`.
- `ruff check` and `ruff format --check` on the module, the test file,
  `__init__` and `stability`; `mypy --strict` on `numerics/linalg/sparse.py` and
  `numerics/linalg/__init__.py`: clean.
