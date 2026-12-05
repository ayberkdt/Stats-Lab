# ADR-0430: MINRES-QLP for singular and incompatible symmetric systems

- Status: Accepted (additive)
- Date: 2026-12-05

## Context

`linalg.minres` solves symmetric indefinite systems, but on a singular operator
it has no reliable stopping signal and its iterate is not the shortest
solution: for an incompatible right-hand side it either breaks down or runs
to the iteration cap with a growing iterate (the pitfalls of its docstring, and
the contrast fixtures below). Document 03 of the mathematical-infrastructure
plan lists MINRES-QLP as the method for singular symmetric systems and the
ledger row MR-03-12 was `deferred` (ADR-0385 named it as a later item). The
method is that of Choi, Paige and Saunders [REF-CHOI-PAIGE-SAUNDERS-2011]:
MINRES followed by a QLP step on the tridiagonal matrix, which returns the
minimum-length solution of a compatible system and the minimum-length
least-squares solution of an incompatible one.

## Decision

`linalg.minres_qlp(operator, data, ...)` returns a `MinresQlpResult`, a
subclass of `KrylovResult` with extra fields `preconditioner_applications`,
`qlp_switch_iteration`, `lanczos_terminated`, `rank_deficient` and `data_norm`
(`beta_1`). Only products with `A` are used (and with an SPD `P` that applies
`M^-1`); the symmetry probe of `linalg.minres` is reused.

What was read: the arXiv preprint arXiv:1003.4042, sections 1 to 8 (the
Lanczos process of section 2, MINRES of section 3, the QLP decomposition of
section 4, MINRES-QLP in section 5 with equations (5.1) to (5.9) and Theorem
5.1, the norm and condition estimates of section 6 with Table 6.1, the
preconditioned Algorithm 1 of section 7.1.3, and sections 7.2 and 7.3 on
preconditioning singular systems). The journal version and the authors'
software (section 10) were not read; the algorithm numbers cited are those of
the preprint. The pages of Algorithm 1 were read from a rendered image,
because the extracted text lost the Greek symbols.

Implemented: Algorithm 1 lines 8 to 36 with the shift `sigma = 0`, the
preconditioner of section 7 (in the `M^-1` convention of `linalg.minres`), the
stopping tests of Table 6.1, the norm estimate (6.2) and the condition estimate
(6.3). Not implemented: the shift, a start vector `x_0` (the minimum-length
property refers to `x_0 = 0`), complex Hermitian systems, the other norm
estimates of section 6.3, and the genuine switch from MINRES to MINRES-QLP of
section 5.5: the iterates are formed by the QLP recurrences from iteration 1
(the `trancond = 1` choice), and `qlp_switch_iteration` only reports the first
iteration whose condition estimate reached `transfer_condition`, the rule of
section 5.5.

### Deviations from the printed algorithm, with the reason

1. Line 33 prints `x_(k-2)^(2) = x_(k-3)^(2) + mu_(k-2)^(3) w_(k-2)^(3)`;
   equation (5.8) of the same paper uses `w_(k-2)^(4)`, the vector finished on
   line 28 by the first right reflection. The implementation follows (5.8). A
   test mutant that uses the printed vector fails ten tests.
2. Line 29 is printed with the condition `k > 2`. The second right reflection
   `P_(k-1,k)` is already nontrivial at `k = 2` (its off-diagonal
   `delta_2^(3)` is `-delta_2^(2) = -beta_2` when `epsilon_2 = 0`), and is the
   identity at `k = 1` (`SymOrtho(0, 0)` below). The implementation applies the
   reflection for every `k`; the mutant that keeps `k > 2` fails eleven tests.
3. `SymOrtho(0, 0)` is not defined in the paper; the code takes `(c, s, r) =
   (1, 0, 0)` (the `_sym_ortho` of `linalg.krylov`). With `s = 0` the
   fictitious reflections at `k = 1, 2` change nothing but a sign, which
   cancels between `w` and `gamma^(4)`.
4. Floating-point rank decisions are thresholds, which the paper leaves to its
   software: the Lanczos process counts as terminated when `beta_(k+1) <= 256 eps
   max(A_k, rho_k)`, or when both `beta_(k+1)` and the last diagonal `|gamma_k^(4)|`
   are at most `singular_tolerance` (default `1e-12`) times that scale; the last
   diagonal counts as zero (`mu_k = 0`, line 32) when it is at most
   `singular_tolerance` times the scale. The ordinary NRBE test on `||A r||` is
   known one iteration late (`psi_(k-1)` is formed in iteration `k`); when it
   fires, `gamma_k` and `beta_(k+1)` are both negligible, so `mu_k` is set to
   zero as at an exact termination and `x_k` is returned, not `x_(k-1)` (the two
   residuals agree, Lemma 6.1, but only `x_k` is minimum-length; returning
   `x_(k-1)` failed on incompatible systems whose termination was lost in
   rounding).
5. `max_condition` (default `1e12`) stops the run when the condition estimate
   reaches it, and the new reason `solution_norm_limit` when `||A|| ||x|| /
   ||b||` reaches it (a legitimate solution has `||x|| <= ||A^+|| ||b||`, so that
   quantity is at most `cond(A)`): the Table 6.1 tests of the paper are
   meaningless for an iterate of huge norm, whose backward error is small
   trivially. Both reasons have `converged = False` and status `"singular"`.
   The defaults of `max_condition`, `singular_tolerance` and
   `transfer_condition` are choices of this library.

### Stop reasons and status

`"zero_rhs"`, `"residual_tolerance"`, `"normal_tolerance"` (converged);
`"condition_limit"`, `"solution_norm_limit"` (status `singular`);
`"true_residual_check"`, `"preconditioner_breakdown"` (status `breakdown`);
`"callback"` (`cancelled`, `converged = False`, ADR-0426); `"max_iterations"`.
`MinresQlpResult.status` overrides the property of `KrylovResult` with the full
table; an unknown reason maps to `"unsupported"`. Every success is confirmed by
the true residual `r = b - A x` and by `||A r||` computed from it (counted
products, one `P` application each with a preconditioner): the label is
`"residual_tolerance"` when `||r|| <= 10 tol (||A|| ||x|| + ||b||)`,
`"normal_tolerance"` when `||A r|| <= 10 tol ||A|| ||r||`, and otherwise
`"true_residual_check"` with `converged = False`.

### Preconditioning

With `P = M^-1` the recurrences run on `M^(-1/2) A M^(-1/2)`. A compatible
system is solved, but the solution is minimum-length for the `M`-norm: the
fixture below is Example 7.1 of the paper (the diagonal scaling there is
replaced by `M^-1 = diag(4, 1, 1, 1)`), where the solution differs from the
Euclidean minimum-length one by more than `0.1`. For an incompatible system
preconditioning changes the least-squares norm; section 7.3 of the paper proposes
larger compatible systems, which are not built here.

## Consequences

New public names in `probstat.linalg` (experimental, module
`linalg.minres_qlp`): `minres_qlp`, `MinresQlpResult`. One equation record
(EQ-LINALG-QLP-001) and one bibliography key are added. Cost per iteration: one
product with `A`, vector updates in about 14 `n` flops as in Table 5.2 of the
paper plus one extra vector of storage; the Lanczos basis is not stored.

Known limits (measured, not fixed): the Lanczos process is not reorthogonalized
(as in the paper). In an informal study that is not part of the test suite,
random symmetric matrices of order 2 to 14 with rank deficiency up to 3 and
compatible or incompatible data (six seeds of 400 matrices, reference
`numpy.linalg.pinv` with a relative cutoff of `1e-10`) gave 2387 of 2400 solutions
within `1e-7` (relative) of the pseudo-inverse solution. Of the other 13, 12
ended with `solution_norm_limit` (not converged); they are mildly incompatible
systems with a null component of `b` near `1e-4` and a clustered spectrum
(`beta_(k+1)` of a few `1e-9` at termination). One case (seed 1, order 8, rank 7)
ended with `"residual_tolerance"` and an iterate of norm `1.4e11`: the backward
error of that iterate is small (it is the exact solution of a nearby nonsingular
system), but it is not the minimum-length solution; the detection limit
`||A|| ||x|| / ||b|| < 1e12` did not catch it (the quantity was `5e11`). A caller
who needs the minimum-length solution of nearly singular data should pass a
tighter `max_condition`.

References: [REF-CHOI-PAIGE-SAUNDERS-2011], [EQ-LINALG-QLP-001],
[EQ-LINALG-KRY-012], [EQ-LINALG-PMR-001].

## Verification evidence

Commands run at the repository root (base 9c55d815):

- `PYTHONPATH="src;tests" python -m pytest tests/test_minres_qlp.py -q -p no:cacheprovider`:
  24 passed.
- The same module under the Python 3.11 interpreter with `python -m unittest
  test_minres_qlp`: 24 tests, OK.
- Oracles are independent of the module: the pseudo-inverse solution in
  `Fraction` arithmetic, once from a rank-revealing elimination of the normal
  system `(A^2 + P_N) x = A b` (with `P_N` the exact projector on the null
  space) and once from a rational eigendecomposition (rows of a `4 x 4`
  Hadamard matrix), and the two routes agree on every Hadamard case.
- Fixtures: `diag(1, 2, 0)` with `b = (1, 1, 0)` and `b = (1, 1, 1)` (solution
  `(1, 1/2, 0)`, residual norm `1`, `||A r|| < 1e-12`); the singular 1-D Neumann
  Laplacian of orders 4, 5, 6, 8 with a compatible and an incompatible right
  side; seven rational spectra of rank 1 to 4; a nonsingular system compared
  with `linalg.minres` and the exact solution; the plain-`minres` contrast on
  `diag(1, 2, 0)` and on the Neumann matrices (the plain iterate is more than
  `1.0` from the minimum-length solution and not converged, MINRES-QLP within
  `1e-10`); a matrix-free Neumann system of order 30 under the no-dense guard;
  Example 7.1 of the paper with a preconditioner.
- Deliberate mutants (kept out of the commit) all fail tests: a flipped sign in
  `delta_k^(3)` (11 failures), `k > 2` on line 29 (11), the printed `w^(3)` of line
  33 (10), a flipped sign of `tau_k` (11), and no zero decision for the last
  diagonal (4).
- `ruff check` and `ruff format --check` on the two new files, `mypy --strict`
  on the new module: clean.
