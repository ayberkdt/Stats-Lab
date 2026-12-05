# ADR-0446: Smoothed-aggregation algebraic multigrid preconditioner

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

Document 03 of the mathematical-infrastructure plan lists algebraic multigrid
adapters among the preconditioners (requirement MR-03-22) and asks every
preconditioner to carry a declared property (SPD, fixed), application counters
and a setup cost (MR-03-21). Jacobi, block Jacobi, SSOR, ILU(0) and IC(0)
exist (ADR-0426); the iteration count of CG with any of them grows with the
mesh on the two-dimensional Poisson matrix `sparse_poisson_2d`. No multigrid
code exists in `src/uncertis` (a search for `multigrid`, `aggregat` and
`prolong` in `src/uncertis` finds only unrelated words). Counters and setup
cost follow the incomplete factorizations: `declared_property`,
`applications`, `transpose_applications` and an operation-count record. The
sources named for the method (Vanek, Mandel and Brezina 1996) were not read in
this work and no bibliography key is added; every definition below is either
labelled "derived here" or "classical, not read", and the module claims to be
a smoothed-aggregation method in the sense of its own definitions
(EQ-LINALG-AMG-001 to EQ-LINALG-AMG-003), not a reproduction of the paper.

## Decision

New module `uncertis.numerics.linalg.amg` (experimental, exported from
`uncertis.numerics.linalg`): `smoothed_aggregation_amg`, `AMGPreconditioner`,
`AMGLevel`, `AMGSetupCost`, `amg_strength_of_connection`, `amg_aggregate`.

### Setup (EQ-LINALG-AMG-001, EQ-LINALG-AMG-002)

1. **Strength.** `j != i` is a strong neighbour of `i` when `a_ij != 0` and
   `|a_ij| >= theta sqrt(a_ii a_jj)` (default `theta = 0.08`, a choice of this
   module).
2. **Aggregation.** Three greedy phases in node order: a free node whose strong
   neighbours are all free becomes a root and takes them; remaining nodes join
   the phase-1 aggregate of their strongest strong neighbour; the rest form
   aggregates of their own. A node without a strong neighbour is a singleton.
   Every aggregate is connected in the strong graph (a star around its root, or
   a node attached to a strong neighbour) and the result depends on the
   numbering.
3. **Prolongator.** The tentative `P0` has one entry `1` per row. With `A_F`
   the matrix `A` whose weak off-diagonal entries are added to the diagonal
   (derived here: this keeps the row sums, `A_F 1 = A 1`), `D_F = diag(A_F)` and
   `rho` the row-sum (Gershgorin) bound `max_i sum_j |A_F_ij| / (D_F)_ii` of the
   spectral radius of `D_F^-1 A_F`, `P = (I - omega D_F^-1 A_F) P0` with
   `omega = 4 / (3 rho)`. The bound is a proven upper bound, not an estimate;
   the factor `4/3` is the customary choice and is not derived here. Rows of
   nodes without strong neighbour stay tentative. `smooth_prolongator=False`
   gives plain aggregation, `omega=` overrides the damping.
4. **Constant vector (derived here).** `(P 1)_i = 1 - omega (A 1)_i / (D_F)_ii`
   on smoothed rows, so the constant vector is reproduced where the row sum of
   `A` vanishes. For the five-point Laplacian `rho = 2`, `omega = 2/3`, interior
   nodes give `1`, edge nodes `5/6` and corner nodes `2/3`; the test checks
   these values on all nodes of a `16 x 16` grid.
5. **Coarse operator.** `A_c = P' A P` by sparse dictionary products
   (counted), symmetrized `(C + C')/2`, entries with
   `|v| <= 1e-14 sqrt(|a_cc a_dd|)` dropped, with `|v|` added to both diagonal entries of a dropped pair so that the dropped matrix stays above `P' A P` (on the Poisson hierarchies tested
   the drop changes nothing: the stored counts agree for the tolerances `0`,
   `1e-14` and `1e-10`).
6. **Levels** are added while the order exceeds `max_coarse_size` (default 100,
   limit `MAX_COARSE_LIMIT = 1000`), fewer than `max_levels` (default 25)
   exist and the aggregation reduces the order.

### V-cycle (EQ-LINALG-AMG-003)

`matvec(r)` is one symmetric V-cycle from a zero guess: `sweeps` forward
Gauss-Seidel sweeps, the coarse correction `x += P B_{l+1} P'(r - A x)`, then
`sweeps` backward sweeps. The coarsest level uses the dense Cholesky factor of
`A_c` (the existing `numerics.linalg.cholesky`) when its order is at most
`max_coarse_size`; if coarsening stopped earlier (stalled aggregation or
`max_levels`) one forward and one backward sweep are used instead and
`coarse_solver` says `"symmetric_gauss_seidel"`. The only dense matrix of the
module is the coarsest one (a test records the single `cholesky` call and
forbids `CSRMatrix.to_dense`). `rmatvec` runs the same cycle (the operator is
symmetric) and is counted in `transpose_applications`.

**Symmetric positive definite, structurally (derived here).** With
`A = L + D + U`, `U = L'`, `S = (D + L)^-1`, `S' = S^T = (D + U)^-1`,
`H = (I - A S)^nu`, `G = I - S' A` (so `H' = G^nu`) and
`X_1 = S + S' - S' A S = (D + U)^-1 D (D + L)^-1`, one cycle with `nu` sweeps
per side is `B = X_nu + H' P B_c P' H`, `X_nu = sum_{k<nu} G^k X_1 (G^k)'`
(checked numerically on a random indefinite `9 x 9` matrix with a positive
diagonal, relative error `4e-12` at `nu = 3`). `X_1` is positive definite
whenever `D > 0`, so `X_nu` is symmetric positive definite and `B` is symmetric
positive definite as soon as `A` is exactly symmetric with a positive diagonal
and `B_c` is symmetric positive semidefinite. By induction over the levels
(`B_c` the dense Cholesky solve, or the Gauss-Seidel pair, which is `X_1`),
**the operator is SPD for every hierarchy the setup accepts, with no
definiteness assumption on `A` or on any `A_l`**; the code keeps the matrices
exactly symmetric (the Galerkin product is averaged into an exactly symmetric
matrix, the drop test is symmetric and never removes a diagonal entry) and checks
the positive diagonal of every level. The setup refuses a non-symmetric matrix,
a non-positive diagonal on any level (named), a coarsest matrix that is not
positive definite, and warns on a stalled hierarchy. For an indefinite `A` the
operator is SPD but can be astronomically ill-conditioned (about `5e22` on a
shifted Laplacian in the review), so "SPD" is a true declaration and a useless
preconditioner.

**The bound `B <= A^-1` (derived here).** Let `A` be symmetric positive
definite, `S = (D + L)^-1` the forward sweep and `S' = S^T = (D + U)^-1` the
backward sweep. In the inner product `<x, y>_A = x' A y` the adjoint of
`Q = I - S A` is `I - S' A`. The error propagation of one cycle is
`E = Q* C Q` with `C = I - P B_c P' A`, where `B_c` is the (symmetric) coarse
solve operator. For every `z`, `<C z, z>_A = ||z||_A^2 - (P'Az)' B_c (P'Az) <=
||z||_A^2` whenever `B_c` is positive semidefinite, and `>= 0` if
`B_c <= A_c^-1` (because then it is at least `<(I - Pi) z, z>_A >= 0` with `Pi`
the `A`-orthogonal projector on `range P`). The Gauss-Seidel sweep is a strict
`A`-norm contraction for symmetric positive definite `A` (classical, not read),
so `<(I - E)x, x>_A >= ||x||_A^2 - ||Q x||_A^2 > 0` for `x != 0`. The operator
`B = (I - E) A^-1` is symmetric because `I - E` is `A`-self-adjoint, positive
definite by the inequality, and `B <= A^-1` (eigenvalues of `B A` in `(0, 1]`)
when `C >= 0`. By induction over the levels with `B_c = A_c^-1` (dense solve) or
the symmetric Gauss-Seidel pair (`I - B_c A_c = Q_c* Q_c >= 0`), each `B_l` is
symmetric positive definite with `B_l <= A_l^-1`. This needs the same number of
forward and backward sweeps; the code uses `sweeps` for both. The bound needs
`A_{l+1} >= P' A_l P`: the symmetrization is exact and the drop is
compensated, `|v|` being added to both diagonal entries of a dropped pair, so
`A_{l+1} - P' A_l P` is a sum of positive semidefinite
`|v| [[1, -sgn v], [-sgn v, 1]]` blocks. Without the compensation, a large
`drop_tolerance` broke the bound (largest eigenvalue of `B A` 1.114 at
tolerance 0.2 on the `16 x 16` Laplacian); with it the estimates are below 1
at 0.02 and 0.2 (`test_drop_keeps_the_inverse_bound`). SPD itself never
depended on the drop.

**Declared property.** The operator is declared `"spd"` because `A` is
symmetric (within `symmetry_tolerance`, default exact; a matrix symmetric only
within a positive tolerance is replaced by `(A + A')/2` and `symmetrized` is
true) with a positive diagonal. Positive definiteness of the fine matrix is not
tested and is not needed (see above): an indefinite matrix fails at a
non-positive diagonal of some level or at the dense Cholesky of the coarsest
level (`ValueError`), or gives an SPD operator that is useless. A
nonsymmetric matrix is refused rather than declared general (the transposed
action of a nonsymmetric cycle would need separate code).

### Counters and cost

`AMGSetupCost` has the fields of `IncompleteSetupCost` (`stored_entries`,
`multiply_adds`, `divisions`, `square_roots`, `attempts`,
`apply_multiply_adds`, `index_probes`) and `levels`, `operator_complexity`
(`sum nnz(A_l) / nnz(A_0)`), `grid_complexity`. One application costs
`sum_{l<c} (2 nu (nnz(A_l) + n_l) + nnz(A_l) + 2 nnz(P_l)) + n_c (n_c + 1)`
multiplications (sweeps count each stored entry and the reciprocal diagonal;
`2 (nnz(A_c) + n_c)` if the coarsest level is smoothed; the hand case of the
tests gives 82). The strength test counts one square root and two
multiplications per stored off-diagonal nonzero, a positive `drop_tolerance`
one square root and two multiplications per tested Galerkin pair, the
reciprocals `1 / a_ii` count as divisions; `AMGSetupCost` states each field.
`AMGLevel.fallback_rows` counts the smoothed rows whose lumped diagonal was
not above `0.1 a_ii`: valid SPD M-matrices (weighted graph Laplacians) get
such rows on coarse levels, where the sum of the weak entries can exceed the
diagonal, and the unlumped `a_ii` is used for them. The first version refused
these matrices; the review reproduced it with a 300-node random graph
Laplacian and with 5 of 30 80-node seeds, now tests. `stalled` (and a
`RuntimeWarning`) report a hierarchy whose coarsest order exceeds
`max_coarse_size`; `amg_aggregate` validates a user `strong` list, and both
public step functions use the keyword `strength_threshold` of the main
function. `AMGLevel` records, per
level, the order, `nnz`, strong entries, number of aggregates, prolongator
`nnz`, `omega`, the spectral bound, the number of unsmoothed rows and the
multiply-adds of the Galerkin product (checked against an independent count in
the tests). The counts are operation counts, not timings.

## Consequences

New names in `uncertis.numerics.linalg`: `smoothed_aggregation_amg`,
`AMGPreconditioner`, `AMGLevel`, `AMGSetupCost`, `amg_strength_of_connection`,
`amg_aggregate` (and `numerics.linalg.amg.MAX_COARSE_LIMIT`), registered as
`numerics.linalg.amg: experimental`. The preconditioner works with `preconditioned_cg`,
`preconditioned_minres` (both check the declaration), `preconditioned_gmres`
and `preconditioner_study`.

Measured on `sparse_poisson_2d(m)` with `b = 1` and the relative tolerance
`1e-8` of `conjugate_gradient` (one run on the reference machine; the tests
assert margins, not these counts):

| `m` | Jacobi | IC(0) | SSOR (`w = 1`) | AMG | AMG levels |
|---|---|---|---|---|---|
| 32 | 59 | 29 | 34 | 11 | 3 |
| 64 | 119 | 52 | 60 | 12 | 4 |
| 128 | 239 | 100 | 118 | 12 | 4 |

The operator complexity is 1.38 at `m = 64` (levels of order 4096, 704, 103,
26). The pure-Python cost is real: the setup takes about 2 s and CG about 2 s
at `m = 128`, and a single AMG iteration costs more than an IC(0) or SSOR one,
so the count ratio overstates the speed ratio; time was measured on one run
only and no speedup is claimed. The measured growth is for this matrix only:
the counts say nothing about other matrices, and no convergence theory with a
mesh-independent bound is claimed (the module did not read one).

Not done: near-null-space vectors other than the constant (elasticity,
rigid-body modes), non-scalar (block) problems, Chebyshev or Jacobi
smoothers, W- and F-cycles, nonsymmetric and indefinite matrices,
level-dependent thresholds, aggregation quality measures, a coarsest-level
direct solver other than the dense one, and a comparison with an external
AMG code (none is installed).

References: [EQ-LINALG-AMG-001], [EQ-LINALG-AMG-002], [EQ-LINALG-AMG-003],
[EQ-LINALG-ILU-001], [REF-GOLUB-VANLOAN-2013] (classical, not read). The paper
of Vanek, Mandel and Brezina (1996) was not read; no bibliography key is
added for it.

## Verification evidence

Commands run at the repository root (base 9d3ca1af):

- `PYTHONPATH="src;tests" python -m pytest tests/test_amg.py -q -p no:cacheprovider`: all tests pass (one slow-tier case is skipped without `UNCERTIS_SLOW=1`; with it the table above is reproduced for Jacobi, IC(0), SSOR and AMG at `128^2` and the ratios are asserted).
- The same module under the Python 3.11 interpreter with `python -m unittest test_amg`.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`, `tests/test_stability.py`, `tests/test_api_reference.py`, `tests/test_math_reference.py`, `tests/test_oracle_registry.py`, and the existing `tests/test_incomplete_factorization.py`.
- Oracles independent of the module: a two-level hierarchy of the 1D Laplacian derived by hand (aggregates `{0,1}`, `{2,3,4,5}`; `omega = 2/3`; `P` with the columns `(2/3, 2/3, 1/3, 0, 0, 0)` and `(0, 1/3, 2/3, 1, 1, 2/3)`; `P'AP = [[2/3, -2/9], [-2/9, 8/9]]`; application cost 70) and recomputed in `Fraction`; a dense `Fraction` evaluation of the two-level V-cycle with the triangular solves of the smoother; the exact `L D L'` pivots of the dense operator of a `6 x 6` grid; the inequality `<A v, B A v> <= <v, A v>`; closed-form row sums of the five-point Laplacian; an independent count of the Galerkin multiply-adds; residuals recomputed from the returned iterates.
- Deliberate mutants (a forward instead of a backward post-sweep, a flipped sign in the prolongator smoother, a restriction without weights, an inverted strength test, a dropped coarse correction, an unsymmetrized Galerkin product, an application cost with one smoothing term missing, no spectral bound in `omega`, an uncounted transposed application) each fail at least one test; the counts are in the notes.
