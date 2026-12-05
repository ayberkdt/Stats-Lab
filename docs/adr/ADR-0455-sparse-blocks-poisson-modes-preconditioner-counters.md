# ADR-0455: Sparse blocks, five-point Laplacian modes and preconditioner counters

- Status: Accepted (tests for two ledger rows; one new experimental class and factory; counters added to two existing classes)
- Date: 2026-12-05

## Context

Three rows of the mathematical-infrastructure ledger were `partial`:

- MR-02-05: `HStackOperator` and `ComposedOperator` were not tested with sparse
  input.
- MR-02-12: the sine modes of `sparse_poisson_2d` were checked at `32^2` only.
- MR-03-21: the incomplete factorizations and the AMG preconditioner carry
  `declared_property`, `applications`, `transpose_applications` and
  `setup_cost`; Jacobi, block Jacobi and the identity had a setup cost
  (Jacobi, block Jacobi) or nothing (the identity) and no counters.

## Decision

1. Stack and composition operators with CSR and CSC blocks are tested against
   exact `Fraction` products of small integer matrices (every float product
   and sum of the data is exact, so the comparison is equality). No change to
   `operators.py`; no defect was found there.
2. The modes of the unscaled matrix `sparse_poisson_2d(nx, ny)` with the
   unknown `(ix, iy)` numbered `ix + nx iy` are
   `v = sin(i k pi/(nx+1)) sin(j l pi/(ny+1))` (`i = ix + 1`, `j = iy + 1`)
   with the eigenvalue `4 - 2 cos(k pi/(nx+1)) - 2 cos(l pi/(ny+1))`: the
   matrix is the Kronecker sum `I (x) T_nx + T_ny (x) I` of the
   `tridiag(-1, 2, -1)` matrices, whose eigenpairs are classical (classical,
   not read). Derived here from the code's docstring and checked by `A v` against
   `lambda v`. The tolerance is `8 * 64 * 2^-52` (about `1.1e-13`): the
   eigenvalue is below 8 and a residual is a few rounding errors of that scale.
   The sine argument is built from the integer `i k` reduced modulo
   `2 (n + 1)`, which is the same number mathematically; without the
   reduction the arguments reach `2e5` and the residual at `256^2` is
   `2.3e-13`, from the argument rounding of the test, not from the matrix.
3. `JacobiPreconditioner` and `BlockJacobiPreconditioner` gain
   `declared_property = "spd"`, `applications` and `transpose_applications`
   (counted in `_forward` and `_transpose`, so a call through `matvec`,
   `rmatvec` or a `CountingOperator` wrapper is counted), and a new
   `IdentityPreconditioner` (factory `identity_preconditioner(size)`) carries
   the same record with an all-zero `setup_cost`. The existing
   `PreconditionerSetupCost` is reused. Nothing about a returned value
   changes: the counted code is the previous code. `declared_property`
   already returned `"spd"` for the two classes by type; the attribute makes
   them uniform with the other preconditioners.
4. Counting convention, as for the other preconditioners: every application is
   counted, including a diagnostic one. `minres`, `minres_qlp` and
   `preconditioned_minres` probe the symmetry of the preconditioner (two
   `matvec` calls, when `symmetry_tolerance` is not `None` and `n > 1`)
   outside their own `preconditioner_applications`; so the counter equals
   `result.preconditioner_applications` plus 2 for them and equals it exactly
   with `symmetry_tolerance=None` or `n = 1`. `conjugate_gradient`, `gmres`,
   `preconditioned_cg` and `preconditioned_gmres` agree exactly.

## Consequences

- `identity_preconditioner` and `IdentityPreconditioner` are new public
  names in `uncertis.numerics.linalg` (experimental through the existing
  registration of `numerics.linalg.preconditioners`); the generated API
  references are regenerated.
- The counters are cumulative and never reset by the library.
- `IdentityOperator` (`operators.py`) is unchanged and stays the
  uncounted identity.

## Verification evidence

Commands run at the repository root (base 25052f56), Python 3.12 unless
stated:

- `python -m unittest tests.test_sparse_blocks_preconditioners`: 23 tests OK;
  also OK under Python 3.11 (uv-managed).
- A deliberately wrong variant (the transposed application of
  `JacobiPreconditioner` incrementing `applications`) fails the counter test;
  the variant is not committed.
- The negative controls of the mode test (wrong eigenvalue, eigenvalue
  without the factor 2, `nx` and `ny` swapped) fail by more than `1e3` times
  the tolerance.
- The documentation, architecture, stability, API reference, math reference,
  oracle registry and contract tests, and the existing preconditioner,
  incomplete-factorization, AMG and operator test modules pass; `mypy
  src/uncertis` reports no issue.
