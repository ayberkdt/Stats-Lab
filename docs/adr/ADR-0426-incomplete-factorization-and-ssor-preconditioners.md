# ADR-0426: ILU(0), IC(0) and SSOR preconditioners, and two Krylov follow-up repairs

- Status: Accepted (additive, with one behaviour change: `converged` is false
  after a callback stop in `conjugate_gradient`, `cgls`, `lsqr`, `lsmr` and
  `minres`; the Taylor-scan helper returns the same value, and a warning is new)
- Date: 2026-12-04

## Context

`numerics.linalg.preconditioners` offers Jacobi and block-Jacobi preconditioners only.
Document 03 of the mathematical-infrastructure plan asks for incomplete
factorizations on the sparse matrices of ADR-0383: ILU(0) for general matrices,
IC(0) with a reliable positivity policy for SPD matrices, and SSOR, each as a
solve (`M z = r`, "solve, not multiply") with a declared property, setup cost,
application counters and a transpose solve; a rule that CG and MINRES accept
only SPD preconditioners; and a measured study of GMRES and CG on a Poisson and
a convection-diffusion matrix. Two repairs were requested from the ledger's
findings: `RemainderTable.window_slope` of `tests/linalg_helpers.py` dropped
`nan` slopes silently, and `minres` reports `converged = True` after a callback
stop (as do `conjugate_gradient`, `cgls`, `lsqr` and `lsmr`, through the shared
`_CONVERGED_REASONS`). The fixture MI-11 was `partial` because near-dependent Arnoldi vectors
were covered by one diagonal matrix only.

## Decision

### ILU(0) (EQ-LINALG-ILU-001)

`numerics.linalg.ilu0(A)` runs the row-ordered (IKJ) elimination restricted to the
stored pattern of `A`: for row `i` and every stored `k < i` in increasing
order, `a_ik <- a_ik / a_kk`, and for every `j > k` stored in both rows `k` and
`i`, `a_ij <- a_ij - a_ik a_kj`. The result is `L` (unit lower) and `U` in one
array with the pattern of `A`. Defining property, derived here: at a stored
`(i, j)` with `j < i` the stored value is `l_ij u_jj = a_ij - sum_k l_ik u_kj`
over the `k < j` for which both factors are stored, and `l_ik`, `u_kj` vanish
outside the pattern, so `(L U)_ij = a_ij`; the case `j >= i` is the same. For a
tridiagonal matrix no fill exists, so `L U = A` is the exact LU factorization.
Every row needs a stored diagonal entry, and that entry may be a stored zero
when elimination makes the pivot nonzero; a pivot that is not finite or has
`|u_ii| <= pivot_tolerance * max_j |a_ij|` (default `8 eps`) is refused with the
row named and is never replaced. A stored zero off the diagonal is part of the
pattern and is filled like any other position (tested at a fill position). The operator is declared `"general"`: for a
symmetric `A`, `L U = L D L'` where `D` can have a negative entry. `matvec`
solves `L U z = r` (forward, then backward substitution), `rmatvec` solves
`U' L' z = r` by the scatter form of the two substitutions, so the transpose is
a solve with the same factors, not a stored transpose.

### IC(0) with a reported shift (EQ-LINALG-ILU-002)

`numerics.linalg.ic0(A)` (symmetric within a tolerance, positive stored diagonal) reads
the lower triangle and computes `l_ij = (a_ij - sum_k l_ik l_jk) / l_jj` over
the stored `j < i` and `l_ii = sqrt(a_ii - sum_k l_ik^2)`. The incomplete
factorization can break down on a symmetric positive-definite matrix whose
dropped fill matters: the 4 x 4 matrix with diagonal 3, `-2` on the first
sub- and superdiagonal and `+2` at the corner positions `(0, 3)` and `(3, 0)`
(the test constant `KERSHAW`) has exact pivots `3, 5/3, 3/5, 1/3` but incomplete
pivots `3, 5/3, 3/5, -5` (both checked in `Fraction` arithmetic). The policy is
explicit. `shift="none"` raises with the row and the pivot. When a shift
above zero is applied `ic0` also issues a `RuntimeWarning` with the accepted
`alpha` and the number of failed attempts: the returned value is the same as
before, the warning is new. A successful IC(0) says nothing about positive
definiteness of `A`: an indefinite matrix with a positive diagonal ends in a
heavy shift (for `[[1, 5], [5, 1]]`, `alpha = 4.096` after thirteen failed
attempts).
When every shift allowed fails, `IncompleteFactorizationError` (a `ValueError`)
names the first and the last shift actually tried and carries the list of
attempts in `.attempts`. `shift="manteuffel"`
(default) factors `A + alpha diag(A)`, the shift of the diagonally scaled matrix
`D^-1/2 A D^-1/2 + alpha I` of Manteuffel, for `alpha = 0, a0, a0 g, a0 g^2,
...` (`a0 = 1e-3`, `g = 2`), up to `max_attempts` attempts, and records every
attempt (`shift_attempts`: shift, failing row, failing pivot) and the accepted
`shift`. The factor then satisfies `(L L')_ii = a_ii (1 + alpha)` and
`(L L')_ij = a_ij` on the stored lower positions. A radicand not above
`pivot_floor` (default `1e-12`) times the shifted diagonal counts as a
failure, so a pivot that is positive only by rounding is not accepted. The loop
ends for any matrix whose shifted version is an H-matrix, which includes every
strictly diagonally dominant one (existence for M-matrices and H-matrices is
Meijerink and van der Vorst, and Manteuffel; classical, not read); otherwise the
function raises after `max_attempts`. The geometric schedule is this ADR's
choice, not a reproduction of Manteuffel's procedure. The operator is declared
`"spd"` (`M = L L'` with a positive diagonal).

### SSOR (EQ-LINALG-ILU-003)

`numerics.linalg.ssor(A, omega=w)` with `0 < w < 2` defines
`M = (D + w L) D^-1 (D + w U) / (w (2 - w))`, `A = L + D + U`. The action solves
`(D + w L) y = w (2 - w) r`, then `(D + w U) z = D y`. The transpose
`M' = (D + w U)' D^-1 (D + w L)' / (w (2 - w))` is solved by
`(D + w U)' s = w (2 - w) r`, then `(D + w L)' z = D s`. When `A` is symmetric
within the tolerance and its diagonal is positive, `U` is replaced by `L'`
(the lower triangle is read), `M = C C'` with
`C = (D + w L) D^-1/2 / sqrt(w (2 - w))`, so `M` is symmetric positive definite
for every `w` in `(0, 2)` and whether or not `A` is positive definite; the
operator is declared `"spd"`. Otherwise it is declared `"general"`. No
factorization is made.

### Plugging in

`preconditioned_cg` and `preconditioned_minres` call the existing solvers after
checking `declared_property(M) == "spd"`; a general ILU(0) is refused with
`ValueError`, and so is an operator of unknown property unless the caller
passes `assume_spd=True` (an operator declared `"general"` is refused even
then). `declared_property` reads the `declared_property` attribute of the
operator, also through `CountingOperator`, so a user operator may carry one.
The check is a declaration, not a test of the operator. The Jacobi and block-Jacobi
preconditioners and `IdentityOperator` are known SPD. `preconditioned_gmres`
accepts every preconditioner (right preconditioning, the solver minimizes the
unpreconditioned residual). Existing solver code is not changed for this.
`preconditioner_study` records, per method and preconditioner, the status,
iterations, operator products, applications of `M^-1` (counted around the
operator), setup multiply-adds, the IC(0) shift (zero for the others), the relative
residual recomputed from `A` and,
if a reference is given, the forward error; it is a table of what happened on
the given matrix and carries no claim of general speedup.
`sparse_convection_diffusion_2d` is the five-point central-difference matrix
with the cell Peclet number as parameter (nonsymmetric for a nonzero value).

### Repairs

1. `RemainderTable.window_slope` (test helper) took the mean of the finite
   slopes and dropped `nan` slopes without a trace; a `nan` appears where a
   remainder is exactly zero, so a window that is half exact zeros reported the
   slope of the other half. The value on a window without `nan` is unchanged
   (the method returns the same float, and the existing tests of
   `tests/test_math_infra_contracts.py` pass unchanged with `RuntimeWarning`
   turned into an error). A window with `nan` slopes now raises a
   `RuntimeWarning` that names the dropped indices, `strict=True` raises
   `ValueError` instead, and `window_report` returns the mean together with the
   indices used and dropped (`WindowSlope`).
2. After a callback stop `converged` was true whatever the residual, in
   `minres` and in the solvers that share `krylov._CONVERGED_REASONS`
   (`conjugate_gradient`, `cgls`, `lsqr`, `lsmr`); `gmres` already returned
   false. With a callback that stops at the second step on the 30-point 1-D
   Poisson system the true residual is above half of `sqrt(30)`, i.e. of
   `||b||`, while `converged` was true. The reason `"callback"` is removed from
   `_CONVERGED_REASONS`: `converged` is now false after a callback stop in all
   five solvers, while `stop_reason` (`"callback"`), `status` (`"cancelled"`)
   and `stopped_by_callback` are unchanged. This is a behaviour change, made
   centrally; the two tests that pinned the old value
   (`CallbackStatusTests` in `tests/test_linalg_minres_preconditioned.py`; the
   frozen-base comparison still agrees because it compares the iterate, counts
   and `stop_reason`) are updated. In `src`, the two callers that pass a
   `callback` (`inverse/iterative.py` and `heat_conduction_inverse.py`) branch
   on `stop_reason`; no code reads `.converged` of such a result. An earlier
   draft added an opt-in `strict_callback` to `minres` only; it is dropped.

### Fixture MI-11

Near-dependent Arnoldi vectors are now compared on five matrices (a clustered
diagonal and a near-Jordan block, a low-rank perturbation of the identity, a
rank-one perturbation with a happy breakdown, a diagonal with spacing `1e-9`)
for GMRES with and without the second orthogonalization pass: every run
reports the true residual (compared with the exact rational residual of the
returned iterate), converges, and needs at most six steps. ILU(0) is exact on
the bidiagonal, dense and diagonal matrices of that set (no fill is dropped),
so it adds nothing there; the preconditioned part uses a 2-D convection-
diffusion matrix on which `L U` differs from `A` (checked in `Fraction`
arithmetic), again with and without the second pass.

## Consequences

New public names in `uncertis.numerics.linalg` (experimental, module
`numerics.linalg.incomplete_factorization`): `ilu0`, `ic0`, `ssor`, `ILU0Preconditioner`,
`IC0Preconditioner`, `SSORPreconditioner`, `IncompleteSetupCost`,
`ShiftAttempt`, `IncompleteFactorizationError`, `declared_property`, `preconditioned_cg`,
`preconditioned_minres`, `preconditioned_gmres`, `preconditioner_study`,
`PreconditionerStudyRow` (with the new field `shift`),
`sparse_convection_diffusion_2d`; the new keyword `assume_spd` of
`preconditioned_cg` and `preconditioned_minres`. The factors are stored as
Python tuples with the pattern of `A`. One application costs `O(nnz)`. The
counted multiply-adds of the ILU(0) setup are linear in `nnz` for bounded row
lengths, but the setup is not `O(nnz)` in time in general: for each stored
`(i, k)` it scans the entries of row `k` right of the diagonal, so a matrix with
a dense row and column costs time quadratic in `n` while the multiply-adds stay
linear. `IncompleteSetupCost.index_probes` counts those scanned entries
(`sum nnz(row k)` over the stored pairs) next to `multiply_adds`. Not done: fill levels
above zero, thresholded ILU, a modified incomplete factorization, an ordering
step before the factorization (the natural ordering is used; ILU(0) and IC(0)
depend on it), a block variant, left preconditioning of GMRES, and a
comparison with SciPy (not installed by the project). Timings are not
recorded: only operation counts.

References: [EQ-LINALG-ILU-001], [EQ-LINALG-ILU-002], [EQ-LINALG-ILU-003],
[EQ-LINALG-KRY-011], [EQ-LINALG-GMRES-001], [EQ-LINALG-PMR-001],
[REF-GOLUB-VANLOAN-2013] (classical, not read). The papers of Meijerink and van
der Vorst (1977), Manteuffel (1980) and the textbook of Saad were not read; no
bibliography key is added for them.

## Verification evidence

Commands run at the repository root (base b19a6e28):

- `PYTHONPATH="src;tests" python -m pytest tests/test_incomplete_factorization.py -q -p no:cacheprovider`: see the notes for the counts (one slow-tier case skipped without `UNCERTIS_SLOW=1`).
- The same module under the Python 3.11 interpreter with `python -m unittest test_incomplete_factorization`: OK.
- Existing tests that touch the edited files: `tests/test_linalg_minres_preconditioned.py`, `tests/test_linalg_gmres.py`, `tests/test_linalg_operators_krylov.py`, `tests/test_math_infra_contracts.py` (with `-W error::RuntimeWarning`).
- Oracles are independent of the module: a rational LU, a rational IKJ ILU(0), a square-root-free rational incomplete `L D L'` (the Cholesky factor is `L sqrt(D)`), the dense SSOR matrix built from its definition in `Fraction` arithmetic and solved exactly, an integer bidiagonal factor whose product `L L'` is exactly representable (the IC(0) factor is then reproduced bit for bit), and exact rational residuals of the returned iterates.
- Deliberate mutants (a flipped ILU update sign, a transpose that repeats the forward solve, a missing square root, a clamped negative pivot, a shift that is not reported, a missing `w (2 - w)` factor, swapped triangles in the SSOR transpose, a CG that accepts a general preconditioner, ILU declared SPD, a zero pivot accepted, a callback stop counted as converged again, a shift that is not warned, an absolute instead of a relative shift, uncounted index probes, a wrapper that hides the declaration, a silent `window_slope`) each fail at least one test; the counts are in the notes.
