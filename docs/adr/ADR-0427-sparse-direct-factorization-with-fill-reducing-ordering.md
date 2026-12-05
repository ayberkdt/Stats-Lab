# ADR-0427: Sparse direct factorization with a fill-reducing ordering

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-04

## Context

The sparse matrices of `numerics.linalg.sparse` (ADR-0383) have iterative solvers
(CG, MINRES, GMRES) and simple preconditioners, but no direct solver: the only
sparse direct route named in the specification is an optional SciPy `splu`.
The saddle-point tools of ADR-0386 factor dense KKT matrices only. A pure
Python sparse factorization is a reference and a test oracle, not a production
solver; the specification forbids calling a dense fallback a sparse
factorization, and forbids silent regularization. The need is a factorization
whose storage is `O(nnz(L) + n)`, whose fill is known before any value is
used, whose failure is a refusal, and which handles the quasi-definite KKT
matrices `[H A'; A -D]` of interior-point and regularized QP methods in a
static ordering.

A search of `src/uncertis/{linalg,optimization,inverse,numerics}` for
`elimination`, `cuthill`, `minimum_degree` and `symbolic` found nothing. The
dense `ReusableCholeskyFactorization` and `symmetric_indefinite_factorization`
are not sparse and are not touched.

## Decision

1. **Module.** `uncertis.numerics.linalg.sparse_factorization` (registered
   experimental in `MODULE_STABILITY`, exported from `uncertis.numerics.linalg`).
   Input is a `CSRMatrix` or `CSCMatrix`, square and EXACTLY symmetric
   (`symmetry_report(tolerance=0.0)`); a matrix symmetric only to rounding is
   refused with `ValueError`. Stored explicit zeros are ignored, so the
   pattern is that of the nonzero entries.
2. **Orderings** (EQ-LINALG-SPCHOL-003). `reverse_cuthill_mckee`: for each
   component a pseudo-peripheral start node by an iteration of the kind attributed to George and Liu
   (BFS from `r`, take the least-degree node of the last level, repeat while the
   number of levels grows), breadth-first numbering with neighbours by
   `(degree, index)`, then reversal (Cuthill and McKee 1969; George and Liu
   1981; classical, not read). `minimum_degree_ordering`: explicit elimination graph
   with a heap and lazy deletion, least `(degree, index)` first, neighbours of
   the eliminated node joined into a clique (Tinney and Walker 1967; George and Liu 1989; classical, not
   read). No quotient graph and no approximate degree: the
   degree is the exact degree of the elimination graph, which keeps the rule
   auditable; the time is proportional to the sum of the squared clique sizes
   (about the LDL' flop count of the resulting ordering), not to the fill. `"natural"` and an explicit
   permutation are also accepted. Convention: `permutation[k]` is the original
   index at position `k`, `B_ij = A_(p_i p_j)`.
3. **Symbolic phase** (EQ-LINALG-SPCHOL-001). The elimination tree by the
   path-compression algorithm attributed to Liu (1990; classical, not read); the pattern of row `k` of `L` is
   the reach in the tree of the upper entries of column `k` (Davis 2006; classical, not read);
   the result (`SymbolicFactorization`) holds the permutation, the parent
   array, the column counts, the full strictly lower pattern, `nnz(L)`,
   the fill-in and the predicted flops. It is reusable for another matrix of the
   same pattern (`sparse_cholesky(matrix, symbolic=...)`, refused if the
   pattern differs).
4. **Numeric phase** (EQ-LINALG-SPCHOL-002). Up-looking Cholesky on the known
   pattern. The pivot `d_k = B_kk - l'l` is accepted when
   `d_k > pivot_tolerance * B_kk` (default `1e-12`, `0` allowed); otherwise the
   result has status `"singular"` (`"nonfinite"` for an infinite or NaN
   pivot), `converged = False`, no factor, the failing position and original
   index, and `solve`/`lower` raise `SparseFactorizationError`. Nothing is
   added to the diagonal. Status `"converged"` means "completed", the only
   success word in document 01's list. `min_pivot_ratio` reports the closest
   call.
5. **Operation count** (derived here). For column `j` with `c_j` entries below
   the diagonal, the entry in position `t` costs `3 + 2 (t - 1)` operations
   (one division, two per earlier entry, two for the pivot update; a
   multiply-add is 2), so `c_j^2 + 2 c_j` per column; Cholesky adds `n` square
   roots. `flops_cholesky = sum (c_j^2 + 2 c_j) + n`, `flops_ldl = sum (c_j^2
   + 2 c_j)`. The numeric phase counts the operations it performs; the count
   equals the prediction in every test. One solve costs `4 sum c_j + 2 n`
   (`+ n` more for the diagonal of the LDL').
6. **Quasi-definite LDL'** (EQ-LINALG-SPCHOL-004). For `K = [H A'; A -D2]`, `H`
   and `D2` symmetric positive definite, eliminating any variable leaves a
   quasi-definite matrix (the primal block is a Schur complement of an SPD
   matrix or `H + a a'/d`, the dual block the negative of the analogous
   expression), so in any symmetric permutation the pivots of primal
   variables are positive and of dual variables negative: the ordering is
   static, no numerical pivoting is done, and the inertia is `(n, m, 0)`
   (Vanderbei 1995, recalled, not read). Pivot signs alone do not prove
   quasi-definiteness: `K = [[-1, 1], [1, -0.1]]` has inertia `(1, 1, 0)` and the
   expected signs when the dual variable is eliminated first, while `H = -1`.
   `sparse_ldl_quasidefinite` therefore factors `H` and `D2` first (in the
   restriction of the chosen ordering; `check_blocks=True`, default) and
   refuses with status `"invalid_structure"` and a reason when a block fails;
   a pivot of the wrong sign or below `pivot_tolerance * |K_kk|` refuses with
   `"singular"`. `check_blocks=False` skips the certification and the result
   says so (`blocks_certified = False`).
7. **No dense storage.** Every array has `O(nnz(L) + n)` entries; the module
   never calls `materialize` or `to_dense` (the tests run a 10^4 grid and a
   6000-unknown KKT system under the dense-materialization guard and with
   `to_dense` patched to fail).
8. **References.** The sources are classical and were not read in this work;
   they are named in plain text in the module docstring, the equation records
   and this record, without bibliography keys and without page numbers (no
   key in `docs/references.md` was added). The
   operation count (Decision 5) and the quasi-definiteness invariant
   (Decision 6) are derived here, the algorithms are written from the
   descriptions in Decisions 2 to 4 and checked against independent oracles.

## Consequences

- Fill is measurable before the numeric phase: on the 100 x 100 five-point grid
  (`n = 10^4`) the symbolic phase gives, per ordering, `nnz(L)` / fill-in /
  `flops_cholesky`: natural 1,000,099 / 970,299 / 100,666,897; reverse
  Cuthill-McKee 681,550 / 651,750 / 52,009,750; minimum degree 221,032 /
  191,232 / 15,328,720 (a measurement of this implementation, not a general
  claim). The natural count is the closed form `(n - nx)(nx + 1) + 2 nx - 1`
  of the envelope. Numeric factorization plus one solve of `A x = 1`,
  measured on the development machine: minimum degree 8.3 s, reverse
  Cuthill-McKee 23.4 s, natural 32.5 s, residuals `7.6e-12`, `3.3e-12`,
  `4.1e-12` (maximum norm). Pure Python ran between `1.8e6` and `3.1e6` counted operations per
  second on this machine (15.3e6 in 8.3 s, the minimum-degree run, which
  includes about 3.7 s of ordering, up to 100.7e6 in 32.5 s); no comparison
  with compiled libraries is made.
- On the saddle-point chain of the tests (2 x blocks primal, blocks dual) the
  natural order, with all dual variables last, fills far more than either
  heuristic (for 500 blocks `nnz(L)` 377,749 against 3,499 for both).
- The reverse Cuthill-McKee ordering is not claimed to minimize fill; on this
  grid it reduced fill against the natural order, on the arrow matrix it
  matches minimum degree, and nothing is claimed beyond the cases measured.
- Not covered: LU for nonsymmetric matrices, supernodal or multifrontal
  methods, approximate minimum degree, nested dissection, numerical pivoting
  for general indefinite matrices (the dense `symmetric_indefinite_factorization`
  remains the tool for those at small size), iterative refinement, and any
  claim of a backward-error bound for the sparse factors.
- A block of a quasi-definite matrix that is exactly positive definite but
  fails the relative pivot test is reported with status `singular` and a
  reason naming the tolerance and the index, not as indefinite; status
  `invalid_structure` is kept for a block pivot that is zero, negative or
  not finite.
- A pivot test relative to `B_kk` refuses a matrix whose pivot lost twelve
  digits; a caller who knows the matrix is that ill conditioned lowers
  `pivot_tolerance`, and the result still reports the smallest ratio.

## Verification evidence

Commands run at the repository root (base b19a6e28) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_sparse_factorization.py`: 40 passed, 1 skipped
  (the slow-tier case) on Python 3.12; `UNCERTIS_SLOW=1 ... -k slow`: the slow
  case passes (numeric natural and reverse Cuthill-McKee factorizations of the
  10^4 grid, residual below `1e-9`). The test module under Python 3.11 is
  reported in the package notes.
- Oracles in the tests (none imports the module): the graph elimination game
  (tree, pattern, column counts, flops for 30 random matrices in four
  orderings each), an exact `Fraction` LDL' of a dense copy (5 x 5 ring matrix
  in four permutations, 25 random quasi-definite systems), a dense float
  Cholesky, a brute-force minimum-degree rule (60 graphs), the skyline closed
  form of the natural grid (counts for `nx` = 3, 6, 15, 40 and 100), hand counts
  of the arrow matrix with the hub first (counts `(4, 3, 2, 1, 0)`, 15 entries,
  fill 6, 55 operations) and last (`(1, 1, 1, 1, 0)`, 9 entries, fill 0, 17
  operations), and manufactured solutions with an exact right-hand side
  (the MI-22 saddle chain with a dual block `-I/2`, 3 and 2000 blocks).
- Negative controls (kept out of the commit, results in the package notes).
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py` and `tests/test_oracle_registry.py`; `ruff
  check` and `ruff format --check` on the new files; `mypy --strict` on
  `sparse_factorization.py`.
