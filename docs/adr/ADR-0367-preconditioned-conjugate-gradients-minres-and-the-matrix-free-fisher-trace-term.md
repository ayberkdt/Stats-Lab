# ADR-0367: Preconditioned conjugate gradients, MINRES and the matrix-free Fisher trace term

- Status: Accepted (three new modules, all meant to be experimental; one optional keyword and one result subclass added to the stable `numerics.linalg.conjugate_gradient`, defaults unchanged)
- Date: 2026-12-04

## Context

`numerics.linalg.krylov` has `conjugate_gradient` (with `verify_residual` and
`raise_on_breakdown` from ADR-0363), `cgls`, `lsqr`, `lsmr`, `hutchinson_trace`
and `KrylovResult`. A search of `src/` for `precondition` and `minres` found no
preconditioner argument for CG and no MINRES: the hits are the unrelated
preconditioned Crank-Nicolson sampler, the IRLS diagonal of
`inverse.linear.flexible_hybrid`, and the module text of `lsmr`, which applies MINRES
to the normal equations of a bidiagonalization (not a solver for a symmetric
indefinite operator). `inverse.gaussian.qoi_covariance` solves "with the prior as a
preconditioner" by a symmetric change of variables inside its own operator, not
through a preconditioner argument, and was left unchanged. Four gaps were open:
CG could not take a preconditioner; there was no Jacobi or block-Jacobi
operator with a stated setup cost; there was no solver for a symmetric
indefinite system, where CG breaks down at the first non-positive curvature;
and the trace term of the Gaussian Fisher information
`tr(R^-1 R_i R^-1 R_j)` existed only in dense form
(`measurement.design.gaussian_fisher_information`, which inverts `R`).

No source was read for this change. Preconditioned CG, Jacobi and block-Jacobi
are textbook material, recorded as classical and not read (EQ-LINALG-KRY-011).
The published MINRES (Paige and Saunders) was not read: the recurrences below
are derived here from the Lanczos recurrence and are not a transcription of any
listing, no reference key is cited for the method, and no equivalence of
numerical behaviour with the published method is claimed. The function keeps the
name `minres` because it computes the minimum-residual iterate over the Krylov
space (EQ-LINALG-KRY-012). The Fisher trace estimator is
derived here (EQ-MEAS-DES-140).

## Decision

1. **Preconditioned CG** (`conjugate_gradient(..., preconditioner=None)`).
   `P` is an SPD operator applied to a residual (`P ~ M^-1`). With
   `preconditioner=None` the unchanged code path runs. With a preconditioner:
   `z = P r`, `p = z`, `rho = r'z`, `alpha = rho / p'M p`, `beta = rho_new /
   rho`, `p = z + beta p`. The stopping test stays on the recursive
   UNPRECONDITIONED residual `||r_k|| <= tol ||b||`, so the tolerance means the
   same with and without `P`; `verify_residual` keeps its meaning (it confirms
   against `b - M x_k`, and a restart also applies `P` to the true residual).
   A non-positive or non-finite `r'P r` (before the loop or in an iteration)
   stops with the new reason `"preconditioner_breakdown"` (`converged = False`)
   or raises `ValueError` with `raise_on_breakdown`, like the curvature
   breakdown. The applications of `P` are counted through a `CountingOperator`:
   one before the loop, then one at the end of every iteration not stopped by
   the tolerance, the callback or a non-positive curvature; the application whose
   `r'P r` is not positive counts, so a preconditioner breakdown in iteration `k`
   has applied `P` `k + 1` times (a restart after `verify_residual` replaces the
   usual application and adds none).
2. **Where the count lives, and why not in `KrylovResult`.** A new field in
   `KrylovResult` changed the golden digest of
   `tests/test_hot_path_equivalence_wave5.py::GoldenTests::test_solver_workloads`
   (the digest hashes `dataclasses.astuple` of the result, so every existing
   result would have changed its digest although no number changed). The count
   is therefore in a subclass `numerics.linalg.PreconditionedKrylovResult` with the one
   extra field `preconditioner_applications`; the default call returns the plain
   `KrylovResult` as before and a preconditioned run returns the subclass.
   `KrylovResult.method` is `"cg"` for both.
3. **Preconditioners** (`numerics/linalg/preconditioners.py`).
   `jacobi_preconditioner(diagonal=None, *, operator=None)` (the diagonal of
   `M` given by the caller or read from an operator exposing a `diagonal`
   attribute or method, such as `DiagonalOperator`; an operator that exposes
   none is refused with `TypeError`) and
   `block_jacobi_preconditioner(blocks, *, symmetry_tolerance=1e-12)` (dense
   diagonal blocks of `M` in coordinate order, each factorized by
   `numerics.linalg.cholesky` and applied by `cholesky_solve`). Both are `OperatorBase`
   subclasses, so they work anywhere an operator does. A non-positive,
   non-finite or empty diagonal, and a block that is empty, ragged, not finite,
   not symmetric within the tolerance or not positive definite, are refused when
   the preconditioner is built (the message names the entry or the block).
   `setup_cost` is a `PreconditionerSetupCost` of operation counts of the
   declared model: diagonal entries inspected, blocks factorized, the
   inner-product terms of the Cholesky recurrence `(b - 1) b (b + 1) / 6` per
   block (checked against an enumeration in the tests) and the multiply-add
   terms of one application (`n` for Jacobi, `b (b + 1)` per block). It is a
   count, not a timing.
4. **MINRES** (`numerics/linalg/minres.py`, `minres(operator, data, ...)`). Derived
   here. Lanczos from `v_1 = r_0 / beta_1` gives `A V_k = V_(k+1) T_(k+1,k)`
   with `T` tridiagonal (`alpha_k` on the diagonal, `beta_(k+1)` off it).
   Minimizing `||b - A x||` over `x_0 + span V_k` is the least-squares problem
   `min_y ||beta_1 e_1 - T_(k+1,k) y||`. Column `k` of `T` is
   `(beta_k, alpha_k, beta_(k+1))` in rows `k-1, k, k+1`. Apply the earlier
   rotation `G_(k-2)` to rows `k-2, k-1` and `G_(k-1)` to rows `k-1, k`
   (`G = [c s; -s c]`): the entry in row `k-2` becomes `eps_k = s_(k-2)
   beta_k`; the entry in row `k-1` becomes `delta_k = c_(k-1) c_(k-2) beta_k +
   s_(k-1) alpha_k`; the entry in row `k` becomes `gbar_k = -s_(k-1) c_(k-2)
   beta_k + c_(k-1) alpha_k`. A new rotation removes `beta_(k+1)`: `gamma_k =
   hypot(gbar_k, beta_(k+1))`, `c_k = gbar_k / gamma_k`, `s_k = beta_(k+1) /
   gamma_k`. The right-hand side `phibar` is rotated the same way: `phi_k = c_k
   phibar_(k-1)`, `phibar_k = -s_k phibar_(k-1)`, `phibar_0 = beta_1`. Writing
   `W R = V` for the triangular factor `R` with columns `(eps, delta, gamma)`
   gives `w_k = (v_k - delta_k w_(k-1) - eps_k w_(k-2)) / gamma_k` and `x_k =
   x_(k-1) + phi_k w_k`; the residual norm is `|s_k| |phibar_(k-1)| =
   |phibar_k|`, nonincreasing as an estimate (the true residual need not be). It
   returns `KrylovResult` with `method =
   "minres"`; `normal_residual_norm` is `nan` (not tracked), the true residual
   is computed when the recursive test fires and once at the end (counted
   products), and `condition_estimate` is the ratio of the largest to the
   smallest `gamma`: in exact arithmetic a lower bound for the condition number
   of `T_(k+1,k)`, whose singular values lie in the spectrum range of `A`, hence
   also for `cond(A)`; in floating point an estimate. Stop reasons: `zero_rhs`,
   `exact`, `residual_tolerance`, `true_residual_check`, `callback`,
   `breakdown`, `max_iterations`. `breakdown` is declared when `gamma_k` is at
   most `8 eps` times the largest scale met so far (a first version tested for
   an exactly zero radius; for `diag(1, 0)` with `b = (1, 1)` the radius in the
   second step was about `1e-16`, not zero, and the iterate grew to `4e15`
   before the budget ended; the relative test stops before that step and
   returns the least-squares iterate of the previous step, whose true residual
   is 1 as the closed form requires). A review showed that this test catches
   only an almost exactly vanishing radius: for an operator that is singular
   only to rounding (a rotated `diag(eig, 0)`, 16 cases) 2 ended in `breakdown`
   and 14 ran to the cap with iterates of norm up to `2e16`, and raising the
   threshold to `1e4 eps` caught 9 of 16. The documents now say so. Convergence
   is no longer taken from the recursive residual alone (review defect D1): the
   stop on `|phibar_k| <= tol ||b||` is confirmed by the true residual
   (`10 tol ||b||`, one extra counted product), otherwise the stop reason is
   `"true_residual_check"` and `converged` is false. On an indefinite operator
   with eigenvalues `2, -1.5, 1, -0.5, 1e-13, -1e-13` the recursive residual was
   `1.5e-3 ||b||` while the true one was `2.4e4 ||b||` (the iterate is formed by
   the short recurrence of directions; the repair, a stored basis or a dense
   least-squares solve per step, is not matrix free and was not made). Refusal of a nonsymmetric operator: the
   public `numerics.linalg.check_operator_symmetry(operator, *, tolerance=1e-8,
   seed=0)` draws two pseudo-random vectors `u`, `w` and refuses when
   `|u'Aw - w'Au| > tol (||u|| ||Aw|| + ||w|| ||Au||)`; it costs two counted
   products, is skipped for `n = 1` or with `symmetry_tolerance=None`, and
   cannot certify symmetry (an operator symmetric on the span of the two probes
   passes). `raise_on_breakdown` is supported.
5. **The trace term** (`measurement/design/information/fisher_trace.py`). For `z` with entries `+-1`,
   `z' R^-1 R_i R^-1 R_j z = (R_i u)' y_j` with `u = R^-1 z`, `y_j = R^-1 R_j
   z`, because `z' R^-1 R_i = (R_i R^-1 z)'` for symmetric `R` and `R_i`. The
   expectation over probes is `tr(R^-1 R_i R^-1 R_j)`. A probe costs `p + 1`
   CG solves for `p` parameters. `gaussian_fisher_trace_term(covariance,
   covariance_derivatives, *, probes, seed, tolerance, max_iterations,
   preconditioner, require_converged, symmetry_tolerance)` returns
   `FisherTraceEstimate`: the `p` by `p` trace matrix, the standard errors
   (sample standard deviation over probes divided by `sqrt(probes)`), the
   variance term `T / 2`, solve and iteration counts, unconverged solves, the
   operator counts and the preconditioner applications. `T_ij = T_ji` by the
   cyclic property of the trace; both orderings come from the same solves and
   are averaged (so the returned matrix is symmetric exactly), and the
   difference of the two orderings is reported (`asymmetry`, `asymmetry_z`) as
   a diagnostic only. It is not a guard for unfinished solves either: with
   `max_iterations=1` on a random SPD 7 by 7 case all 1200 solves were
   unconverged and the estimate was 45 standard errors from the dense value
   while `asymmetry_z` was 3.5 (`require_converged` and `unconverged_solves` are
   the guard). A mean gap below `max(1000 eps, 10 tolerance)` times the mean
   `|a_ij| + |a_ji|` is read as zero, because for commuting `R^-1 R_i` and
   `R^-1 R_j` (for example the variance and nugget derivatives) both orderings
   are equal in exact arithmetic and the ratio of two rounding quantities had
   given 4.04 and 9.6 in review and test runs. It does NOT detect a nonsymmetric derivative operator: the two
   orderings have the same expectation also then, as a trace argument and a
   probe run showed (a first version of the test expected a large `asymmetry_z`
   for a nonsymmetric `R_j` and got 0.67). Symmetry of `R` and of every `R_i`
   is therefore probed up front with `check_operator_symmetry`.
   `matrix_free_gaussian_fisher_information` adds the mean term `mu_i' R^-1
   mu_j` (`p` more solves, symmetrized) and returns the existing
   `measurement.design.GaussianFisherInformation` (inside `MatrixFreeGaussianFisher`), so
   the result is compared with `measurement.design.gaussian_fisher_information` entry by
   entry; no second formula for the dense case was written. A solve that does
   not converge raises by default (`require_converged`), because a loose solve
   biases every entry in a way the standard error does not show.
6. **Not changed.** `hutchinson_trace`, `lanczos_eigenpairs`, `lsmr` and the
   solve in `inverse.gaussian.qoi_covariance` are untouched. The existing diagonal-plus-
   rank structure of `numerics.linalg.covariance_operators` was not given a preconditioner
   adapter; a caller passes a Jacobi or block-Jacobi operator.
7. **Stability.** `uncertis.numerics.linalg` is stable and `uncertis.measurement.design` is
   experimental. `numerics.linalg.preconditioners` and `numerics.linalg.minres` are new modules in a
   stable package and should be registered as experimental in
   `uncertis.core.stability.MODULE_STABILITY` by integration (the file was
   not edited here); until then `docs/api-signatures.json` lists their names as
   stable. The new keyword `preconditioner` of the stable `conjugate_gradient`, the
   stop reason `"preconditioner_breakdown"` and `PreconditionedKrylovResult` are
   additions to a stable function; defaults and results of existing calls are
   unchanged (see Verification). `measurement.design.information.fisher_trace` is experimental through its
   package.

## Consequences

- A preconditioned solve is one keyword away, and the cost of the preconditioner
  is stated (setup terms, applications). On a diagonal-plus-Laplacian system
  with a diagonal spread of `1e6` (n = 60) Jacobi preconditioning takes 13
  iterations instead of 393.
- MINRES solves a symmetric indefinite system where CG breaks down at once, at
  one extra Lanczos vector per step and two extra products for the symmetry
  probe.
- The Fisher trace term scales to operator-only covariances with a stated
  standard error and exact solve counts. It is a sampling estimate: the error
  falls like `1 / sqrt(probes)` and is zero only where the matrix `R^-1 R_i R^-1
  R_j` is diagonal.
- `PreconditionedKrylovResult` is a second result type of `conjugate_gradient`;
  code that tests `type(result) is KrylovResult` sees the subclass only for
  preconditioned runs.
- Not covered: preconditioned MINRES, incomplete factorizations or multigrid, a
  preconditioner from `CovarianceLike` objects, and a batched solve of the
  `p + 1` systems with one Krylov space.

## Verification evidence

All commands from the repository root with `PYTHONPATH="src;tests"`.

- Bit identity of the default call. `tests/krylov_cg_base_snapshot.py` holds
  `conjugate_gradient`, `KrylovResult`, `_finish` and the helpers copied from
  `src/uncertis/numerics/linalg/krylov.py` at base commit `fc630761`; an `ast` comparison of
  every definition in the copy with the base text (the file was read with
  `git show fc630761:src/uncertis/numerics/linalg/krylov.py`) gave `True` for all 11
  definitions. `test_default_call_on_69_cases` compares every field of the result
  by `repr` on 69 problems (SPD, ill-conditioned, indefinite, zero right-hand
  side, with `verify_residual`, start vectors, tight and loose tolerances,
  iteration caps) and the breakdown error text. A separate sweep of 600 random
  problems (sizes 1 to 12, four kinds of matrix, random options) gave 600
  identical results of type `KrylovResult`. The golden digests of
  `test_hot_path_equivalence_wave5.py` pass (it failed with the first version that
  added a field to `KrylovResult`).
- Preconditioned CG against exact elimination: for the diagonal-plus-Laplacian
  system the solution agrees with a `Fraction` elimination to 1e-8 relative and
  the iterations drop from 393 to 13; the callback test shows the recursive
  residual equals `||b - A x_k||` recomputed in exact arithmetic to 1e-9
  `||b||` at every iteration; with `P` Jacobi on a diagonal `M` and block-Jacobi
  on a block-diagonal `M` one iteration suffices; the application count equals
  `iterations` for a converged run and `iterations + 1` for a run stopped by the
  cap; negative, zero and late-indefinite preconditioners end with
  `"preconditioner_breakdown"` or raise.
- MINRES against `Fraction` elimination on indefinite diagonal and tridiagonal
  systems (n = 4, 9, 16), the monotone residual history, `diag(1, 0)` with an
  inconsistent right-hand side (breakdown, true residual 1), the symmetry
  refusal and the other refusals.
- The trace term against the dense trace built in the test from exact rational
  arithmetic on the float entries (exponential kernel, `R = sigma^2 K(ell) + nu
  I`, parameters `(sigma^2, ell)`, 400 probes, seed 11): all four entries within
  1 standard error (z-values -0.21, 0.31, 0.31, -0.94), the matrix symmetric
  bit for bit, and the diagonal case exact to 1e-12 (every probe gives the same
  value, because `R^-1 R_i R^-1 R_j` is diagonal and `z_a^2 = 1`).
- `python -m pytest tests/test_preconditioned_solves.py -q -p no:cacheprovider`:
  43 passed (31 in the first commit). Under Python 3.11.15 (`python.exe -m unittest test_preconditioned_solves`):
  43 tests OK. Ruff and mypy on the new and edited source files: clean.
- Contract tests: `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py` (after
  `tools/generate_api_reference.py`) and `tests/test_release_evidence.py` (after
  `tools/generate_api_signatures.py`) pass; `tests/test_oracle_registry.py` passes
  (no stored data file was added and no `test_af_` test).

## Provenance

The MINRES recurrences were derived from the Lanczos relation and the Givens
algebra in step 4 and checked against exact elimination; the first version of the
breakdown test and the first version of the asymmetry test were wrong and were
corrected as described in steps 4 and 5. No published listing of MINRES was
consulted, and none is reproduced.

## Review fixes

A review of the first commit (accept with fixes) led to a second commit:

- D1: `minres` confirms a recursive stop against the true residual
  (`"true_residual_check"`, not converged); tests on rotated near-singular
  operators with eigenvalues `+-1e-8` to `+-1e-13` (6 seeds each) require that
  every converged run has a true residual within `10 tol ||b||` and that the guard
  fires at least once.
- D2: every statement that a singular inconsistent system stops with
  `breakdown` was corrected (module and function docstrings, EQ-LINALG-KRY-012,
  this ADR, the guide). The tests require that such runs are never reported
  converged and that a breakdown, when it happens, has the least-squares residual.
- D3: the local path was removed from this ADR.
- D4 and U2: see step 5; tests: commuting pair (variance and nugget, 400 probes)
  gives `asymmetry_z == 0.0`, and the unfinished-solves case shows the diagnostic
  is not a guard.
- D5: `matrix_free_gaussian_fisher_information` checks the mean vectors before
  any solve (test with a counting operator: zero products).
- U1, U3, U5, U6, U7 and U4: wording corrected as stated above and in the
  records.
- T1 to T6: an exact Krylov minimum-residual oracle (power basis in `Fraction`
  arithmetic) for the recursive residual history, the hard MINRES cases, bit
  identity on `CallbackOperator` and `DiagonalOperator` with a callback and
  several stop reasons, plain-CG exactness for diagonal `R`, restart and
  stagnation with a preconditioner, and the application count at a breakdown.
- D6 stays an integration item (registration of `numerics.linalg.minres` and
  `numerics.linalg.preconditioners` as experimental).
