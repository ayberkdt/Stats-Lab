# ADR-0430: MINRES-QLP for singular and incompatible symmetric systems

- Status: Accepted (additive)
- Date: 2026-12-05

## Context

`numerics.linalg.minres` solves symmetric indefinite systems, but on a singular operator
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

`numerics.linalg.minres_qlp(operator, data, ...)` returns a `MinresQlpResult`, a
subclass of `KrylovResult` with extra fields `preconditioner_applications`,
`qlp_switch_iteration`, `lanczos_terminated`, `rank_deficient` and `data_norm`
(`beta_1`). Only products with `A` are used (and with an SPD `P` that applies
`M^-1`); the symmetry probe of `numerics.linalg.minres` is reused.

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
preconditioner of section 7 (in the `M^-1` convention of `numerics.linalg.minres`), the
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
   `P_(k-1,k)` is already nontrivial at `k = 2`: from lines 12 to 16 and the
   initial values of line 3, `delta_2^(2) = beta_2 (alpha_1 + alpha_2) /
   sqrt(alpha_1^2 + beta_2^2)`, and `delta_2^(3) = -delta_2^(2)` when `epsilon_2 =
   0`, which is nonzero whenever `alpha_1 + alpha_2 != 0`. At `k = 1` the
   reflection is the identity (`SymOrtho(0, 0)` below). The implementation applies
   the reflection for every `k`; the mutant that keeps `k > 2` fails eleven
   tests.
3. `SymOrtho(0, 0)` is not defined in the paper; the code takes `(c, s, r) =
   (1, 0, 0)` (the `_sym_ortho` of `numerics.linalg.krylov`). With `s = 0` the
   fictitious reflections at `k = 1, 2` change nothing but a sign, which
   cancels between `w` and `gamma^(4)`.
4. Floating-point rank decisions are thresholds, which the paper leaves to its
   software. (a) The Lanczos process counts as terminated when `beta_(k+1) <=
   256 eps max(A_k, rho_k)` (Table 6.1 prints `beta_(k+1) <= n ||A|| eps`), or
   when both `beta_(k+1)` and `|gamma_k^(4)|` are at most `singular_tolerance`
   (default `1e-12`) times that scale. (b) **The run also ends when the last
   pivot `|gamma_k^(4)|` of `L_k` is at most `singular_tolerance` times
   `max(A_k, rho_k)`, whatever `beta_(k+1)` is** (and `mu_k = 0`, line 32). Reason
   (derived here): while the Lanczos process has not ended, `beta_2, ...,
   beta_(k+1)` are nonzero, `T_(k+1,k)` has full column rank and the lower
   triangular `L_k` satisfies `|gamma_k^(4)| >= sigma_min(L_k) = sigma_min(T_(k+1,k))
   > 0`; for nonsingular `A` this is at least `sigma_min(A)`. A negligible last
   pivot therefore occurs only at termination, and cannot fire spuriously above
   the `singular_tolerance` level. The first version of this module waited for
   `beta_(k+1)` to be small as well (rule (a) only); on mildly incompatible data
   the pivot is negligible while `beta_(k+1)` is between `1e-7` and `0.4` of the
   scale, so the run continued into the loss-of-orthogonality regime, where the
   recursive residual can fall below the minimum residual and the test `phi <=
   tol (A chi + beta_1)` becomes vacuous because `A chi` is huge. (c) At a
   rank-deficient end the NRBE test `||A r|| <= tol ||A|| ||r||` cannot hold
   when `||r||` (the null part of `b`) is tiny, even for the correct iterate, so
   the true `||A r||` is also compared with `||A|| (||A|| ||x|| + ||b||)`
   (factor `10 tol + 64 eps`). This acceptance is a library choice, not from the
   paper. (d) The second NRBE test is evaluated one iteration late (`psi_(k-1)`
   is formed in iteration `k`, from `gamma_k` and `delta_(k+1) = -c_(k-1,1)
   beta_(k+1)`); when it fires, `gamma_k` and `delta_(k+1)` are negligible and
   `mu_k` is set to zero as at an exact termination, and `x_k` is returned, not
   `x_(k-1)` (the residuals agree, Lemma 6.1, but only `x_k` is minimum-length: if
   `A r_(k-1) = 0` with `r_(k-1) != 0` then `K_k(A, b)` contains the null part of
   `b`, so `K_(k+1) = K_k` and `ell = k`, hence (5.5) applies). Tests with a
   mutant that returns `x_(k-1)` fail (2 failures for the late test, 17 for the
   pivot rule).
5. `max_condition` (default `1e12`) stops the run when the condition estimate
   reaches it (`"condition_limit"`), and `"solution_norm_limit"` stops it when
   `||A|| ||x|| / ||b||` reaches it: this is the relative form of the
   `||x_k|| >= maxxnorm` entry of Table 6.1 ("regularization attempts"). A
   legitimate solution has `||x|| <= ||A^+|| ||b||`, so that quantity is at most
   `cond(A)`; for an iterate of huge norm the backward-error tests are vacuous.
   Both reasons have `converged = False` and status `"singular"`. The defaults of
   `max_condition`, `singular_tolerance` and `transfer_condition` are choices of
   this library.
6. `beta_1` and `alpha_k` are formed from unit-size vectors (`u = q_k / beta_k`,
   `alpha_k = u' A u`, `beta_1` from `b / max|b_i|`, `beta_(k+1)` by `hypot` without a
   preconditioner), so that `b` at `1e-300` or `1e170` works as in `numerics.linalg.minres`;
   without a preconditioner a failed start is reported as `"breakdown"`, not as
   `"preconditioner_breakdown"`.

### Stop reasons and status

`"zero_rhs"`, `"residual_tolerance"`, `"normal_tolerance"` (converged);
`"condition_limit"`, `"solution_norm_limit"` (status `singular`);
`"true_residual_check"`, `"preconditioner_breakdown"`, `"breakdown"` (a non-finite
`rho_k` or `beta_(k+1)`, or a failed start; status `breakdown`);
`"callback"` (`cancelled`, `converged = False`, ADR-0426); `"max_iterations"`.
`MinresQlpResult.status` overrides the property of `KrylovResult` with the full
table; an unknown reason maps to `"unsupported"`. Every success is re-checked with the true residual `r = b - A x` and the true `||A r||`
computed from it (counted products, one `P` application each with a
preconditioner): the label is `"residual_tolerance"` when `||r|| <= 10 tol (||A||
||x|| + ||b||) + 64 eps ||b||`, `"normal_tolerance"` when `||A r|| <= (10 tol + 64 eps)
||A|| ||r||` or, at a rank-deficient end, `||A r|| <= (10 tol + 64 eps) ||A|| (||A||
||x|| + ||b||)` (deviation 4c), and otherwise `"true_residual_check"` with
`converged = False`. The check is as strict as its scale `tol (||A|| ||x|| +
||b||)`, which is why an iterate of huge norm is stopped by `solution_norm_limit`
and why the pivot rule of deviation 4b matters.

### Preconditioning

With `P = M^-1` the recurrences run on `M^(-1/2) A M^(-1/2)`. A compatible
system is solved, but the solution is minimum-length for the `M`-norm: the
fixture below is Example 7.1 of the paper (the diagonal scaling there is
replaced by `M^-1 = diag(4, 1, 1, 1)`), where the solution differs from the
Euclidean minimum-length one by more than `0.1`. For an incompatible system
preconditioning changes the least-squares norm; section 7.3 of the paper proposes
larger compatible systems, which are not built here.

## Consequences

New public names in `uncertis.numerics.linalg` (experimental, module
`numerics.linalg.minres_qlp`): `minres_qlp`, `MinresQlpResult`. One equation record
(EQ-LINALG-QLP-001) and one bibliography key are added. Cost per iteration: one
product with `A`, vector updates in about 14 `n` flops as in Table 5.2 of the
paper plus one extra vector of storage; the Lanczos basis is not stored.

Known limits (measured): the Lanczos process is not reorthogonalized (as in the
paper). Informal studies that are not part of the test suite, with reference
`numpy.linalg.pinv` (relative cutoff `1e-10`) and "wrong" meaning a result with
`converged = True` whose solution is more than `1e-7` (relative) from the
pseudo-inverse solution:

- Six seeds of 400 random symmetric matrices of order 2 to 14 with rank
  deficiency up to 3 and compatible or incompatible data: 2400 solutions within
  `1e-7`, 0 wrong acceptances; 2 runs (both in seed 2) ended `true_residual_check` (not
  converged) and none ended `solution_norm_limit` or `condition_limit`.
  The first version had 12 `solution_norm_limit` stops and 1 wrong acceptance in the
  same 2400 systems. Those 12 were strongly incompatible systems (`||N'b||` from
  0.22 to 2.0), not mildly incompatible ones as an earlier version of this
  record said: `||A r_k|| / (||A|| ||r_k||)` stalled between `6e-10` and `4e-9`,
  above `tol = 1e-10`, before orthogonality was lost; the pivot rule ends those
  runs now.
- 600 random systems of order 6 to 14, rank deficiency 1 or 2, nonzero
  eigenvalues in `+-[0.5, 3]`, `b = A z + delta v` with `v` a unit null vector and
  `delta` from `1e-7` to `1e-4`: 590 converged and correct, 10 ended
  `true_residual_check` (not converged), 0 wrong. The first version accepted a wrong
  iterate of norm `1e7` to `1e12` in about half of them (an independent review
  measured 303 of 600), and failed on the order-6 Neumann matrix with `b = e_1 - e_6 +
  1e-7 ones` (`||x|| = 1.8e8`); that input is now a regression test.

These counts hold at the default `tolerance = 1e-10` only. An independent
review ran the same batteries at `tolerance = 1e-8` and measured 34 of 3000
systems (3 of the 2400 in the first study, 31 of the 600 mildly incompatible
ones) reported `converged` with `"residual_tolerance"` and an answer that is not
the minimum-length solution (errors up to `6.5e6`, condition estimates `1e11` to
`1e12`, just under `max_condition`). The algorithm is unchanged: the vacuous
scale `tol (||A|| ||x|| + ||b||)` of the recursive test grows with the
tolerance, and a smaller `max_condition` is the available guard. The same review
found that the late test (deviation 4d) left the solution-norm estimate `chi`
formed with the dropped `mu_k`, so the final check used a `chi` too large by
180 to `6.5e6` times in 8 of 2400 runs that ended there; `chi` is now rebuilt for
the returned iterate (an instrumented run over 257 such cases shows `chi` equal to
`||x||` to `1.5e-14`; `chi` is not a public field, so no test observes it).
`b` near `1e-300` with a preconditioner can underflow in `q'z` (the solution is
correct, the run is reported not converged).

Not converged results are never wrong in these studies, but some correct
results are reported as `true_residual_check` because the re-check uses the
strict tolerance. No advice to tighten `max_condition` is needed for this
case; the earlier suggestion is withdrawn.

References: [REF-CHOI-PAIGE-SAUNDERS-2011], [EQ-LINALG-QLP-001],
[EQ-LINALG-KRY-012], [EQ-LINALG-PMR-001].

## Verification evidence

Commands run at the repository root (base 9c55d815):

- `PYTHONPATH="src;tests" python -m pytest tests/test_minres_qlp.py -q -p no:cacheprovider`:
  36 passed.
- The same module under the Python 3.11 interpreter with `python -m unittest
  test_minres_qlp`: 36 tests, OK.
- Oracles are independent of the module: the pseudo-inverse solution in
  `Fraction` arithmetic, once from a rank-revealing elimination of the normal
  system `(A^2 + P_N) x = A b` (with `P_N` the exact projector on the null
  space) and once from a rational eigendecomposition (rows of a `4 x 4`
  Hadamard matrix), and the two routes agree on every Hadamard case.
- Fixtures: `diag(1, 2, 0)` with `b = (1, 1, 0)` and `b = (1, 1, 1)` (solution
  `(1, 1/2, 0)`, residual norm `1`, `||A r|| < 1e-12`); the singular 1-D Neumann
  Laplacian of orders 4, 5, 6, 8 with a compatible and an incompatible right
  side; seven rational spectra of rank 1 to 4; a nonsingular system compared
  with `numerics.linalg.minres` and the exact solution; the plain-`minres` contrast on
  `diag(1, 2, 0)` and on the Neumann matrices (the plain iterate is more than
  `1.0` from the minimum-length solution and not converged, MINRES-QLP within
  `1e-10`); a matrix-free Neumann system of order 30 under the no-dense guard;
  Example 7.1 of the paper with its printed scaling `D` and the printed vectors
  (`x = (3.0092, 2.9908, 3.0000, 3.0092)`, `y = (3.5739, 3.6819, 9.6909, 0.93156)`,
  agreement to the printed digits); mildly incompatible Neumann matrices and a
  seeded `8 x 8` Hadamard battery with no wrong acceptance; data scales `1e-300` to
  `1e170`; the reasons `solution_norm_limit`, `condition_limit`, `true_residual_check`
  and the status mapping.
- Deliberate mutants (kept out of the commit) all fail tests: a flipped sign in
  `delta_k^(3)` (11 failures of the first 24 tests), `k > 2` on line 29 (11), the printed
  `w^(3)` of line 33 (10), a flipped sign of `tau_k` (11), no zero decision for the
  last diagonal (4); and, of the 36 tests, no pivot rule (3), no rank-deficient
  acceptance (3), `beta_1` from the unscaled dot product (3 failures, 3 errors), the late
  test returning `x_(k-1)` (2) and the pivot rule returning `x_(k-1)` (17).
- `ruff check` and `ruff format --check` on the two new files, `mypy --strict`
  on the new module: clean.
