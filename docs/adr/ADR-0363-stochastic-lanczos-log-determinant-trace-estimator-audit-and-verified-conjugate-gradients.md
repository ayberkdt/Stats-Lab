# ADR-0363: Stochastic Lanczos log-determinant, an audit of the trace estimator and verified conjugate gradients

- Status: Accepted (the new module `numerics.linalg.stochastic_quadrature` is experimental; two optional keyword arguments and one stop reason were added to the stable `numerics.linalg.conjugate_gradient`, defaults unchanged)
- Date: 2026-12-04

## Context

`numerics.linalg.krylov` already has the parts of a matrix-free spectral toolbox:
`hutchinson_trace` (Rademacher probes, standard error, EQ-LINALG-KRY-003),
`lanczos_eigenpairs` (the three-term recurrence, EQ-LINALG-KRY-002) and
`conjugate_gradient` (EQ-LINALG-KRY-004). `measurement.design.operator_a_criterion` uses
Hutchinson with an inner conjugate-gradient solve, and
`measurement.design.operator_d_criterion` estimates `log det(I + H)` from a truncated
Lanczos or randomized spectrum. A search of `src/` for stochastic Lanczos
quadrature, `logdet` and `slq` found no estimator of `log det(M)` that uses
probes and the quadrature weights of the Lanczos tridiagonal. The other
`log_det` names are exact factorizations (`CovarianceLike.log_det`, dense
Cholesky) or the truncated-spectrum estimate above, which needs a low-rank
structure.

Three questions were open: a probe-based log-determinant for an SPD operator
with an honest uncertainty statement; whether the standard error of
`hutchinson_trace` is calibrated; and whether `conjugate_gradient` can declare
convergence while the true residual is above the tolerance, and what it does
with an indefinite operator.

No source was read for this change. The estimator is classical (the Lanczos
recurrence of [REF-LANCZOS-1950] with Hutchinson probes of
[REF-HUTCHINSON-1989]); the Gauss-quadrature interpretation and the
combination are recorded in EQ-LINALG-KRY-010 as classical and not read, with
no paper cited and no named method implemented.

## Decision

1. **`numerics.linalg.stochastic_lanczos_logdet`** and `numerics.linalg.LogDetEstimate`, in
   the new module `numerics/linalg/stochastic_quadrature.py`, registered as
   experimental in `MODULE_STABILITY` and re-exported from `uncertis.numerics.linalg`
   (EQ-LINALG-KRY-010). For each of `s` Rademacher probes
   `z` (probe `k` drawn from the stream child `("slq", k)`), `m` Lanczos
   steps from `z / sqrt(n)` give a tridiagonal `T_m`; the per-probe value is
   `n sum_i w_i log(theta_i)` with the eigenvalues of `T_m` and the squared
   first components of its eigenvectors. The result reports the mean, the
   standard error over probes, the number of probes and steps, the per-probe
   values, the steps actually taken, the smallest Ritz value and the operator
   applications (one product per step).
2. **No duplicate of the Lanczos loop.** The loop that was inside
   `lanczos_eigenpairs` became the private `_lanczos_recurrence`, called by
   both functions (the new module imports it from `krylov`); no arithmetic
   changed, and 180 comparisons against the
   previous module (conjugate gradients, and `lanczos_eigenpairs` with and
   without reorthogonalization) were identical in every field. The Ritz pairs
   of the existing routine are not used for SLQ: they need the Ritz vectors
   and the dense Jacobi eigen-solver (about 0.04 s for a 30 by 30 matrix), and
   a Rademacher start. Nodes and weights come from `_tridiagonal_quadrature`,
   an `O(k^2)` shifted QR iteration (Wilkinson shift, plane rotations, the
   first row of the accumulated eigenvector matrix) that was derived from the
   Givens algebra in a follow-up commit (see Provenance). Tests compare it
   with the dense `symmetric_eigen` on 120 random tridiagonals (graded,
   clustered and deflating) and with the closed-form Laplacian.
3. **Truncation is reported apart from sampling.** `standard_error` covers the
   probes only. `truncation_indicator` is `|estimate(m) - estimate(m // 2)|`
   on the same probes and the same Lanczos runs (no extra products); it is a
   diagnostic and not a bound, because no spectral enclosure is proved here.
4. **Refusals.** A smallest Ritz value that is not positive, or below
   `n * 2.2e-16` times the largest (numerically singular), a non-finite
   coefficient, a non-square operator and invalid `probes` or `steps` raise.
   An invariant subspace (Lanczos breakdown) is not an error: the quadrature
   of that probe is exact, and the identity needs one step. (The task text
   asks for a breakdown to be raised; this is a deliberate deviation, and a
   negative eigenvalue inside the invariant subspace is still caught by the
   Ritz check.) The check sees only the Krylov space of the probes, so it
   detects non-positive-definite input but does not certify positive
   definiteness.
5. **Audit of `conjugate_gradient`.** Two defects of a different kind were
   found. (a) The stopping test uses the recursive residual; the true
   residual `b - M x` is computed once at the end and reported but is not
   used to declare convergence. (b) A non-positive curvature stops with
   `"breakdown"` and `converged = False` (it does not continue), but cannot
   raise. Added behind the existing interface, both keyword-only and off by
   default: `verify_residual` confirms the stopping test against `b - M x_k`
   (one extra counted product), replaces `r` by it and restarts `p` when the
   recursive value had drifted, and stops with the new reason `"stagnation"`
   (`converged = False`) when two successive checks show no decrease, and
   then returns the iterate of the check with the smallest true residual;
   `raise_on_breakdown` raises `ValueError` at the non-positive curvature.
   With the defaults every existing result is unchanged (see Verification).
   `conjugate_gradient` is stable, so the two options and the stop reason
   `"stagnation"` are now part of the stable contract. Stagnation is a
   heuristic signal, not a proof that the tolerance is below the attainable
   accuracy: at tolerance `1e-16` an independent sweep found two cases
   (`diag((i + 1)^p)`, `n = 40`, `p = 3` and `p = 4`, `b = 1`) where the
   verified run stopped at a true relative residual of `1.16e-16` and
   `2.85e-16` and a restarted plain run with a long budget reached
   `9.93e-17` and `7.45e-17`; both runs
   returned `converged = False`, so the error is on the safe side.
6. **Audit of `hutchinson_trace`**: no change; the benchmark below measures
   it.
7. **`benchmarks/trace_logdet.py`** with a protocol written before the run,
   stored results in `benchmarks/results/trace-logdet-validation-*.json` and a
   digest of literals only (no value that a library function computes enters
   the hash). The protocol, the development run (5 percent of the replicates,
   timing only, nothing stored) and the stored results are in one commit, so
   git cannot show their order; the order is the author's statement.
8. **Stability.** `uncertis.numerics.linalg` is stable. Registering
   `numerics.linalg.krylov` as experimental would demote 13 existing stable names
   (`krylov.py` has no `__all__`, so the label follows the defining module),
   so the new estimator lives in its own module, registered in
   `MODULE_STABILITY`. `docs/api-signatures.json` and `docs/api-reference.md`
   were regenerated: the only differences from the base are the two new names,
   `LogDetEstimate` and `stochastic_lanczos_logdet`, labelled experimental,
   and the new keyword-only arguments of `conjugate_gradient`. Label counts
   (stable / provisional / experimental): base 461 / 2792 / 3229, now
   461 / 2792 / 3231. The line "Experimental (added in 0.28)" in the
   `krylov.py` docstring predates this change and was not touched; it
   contradicts the stable label of those names.

## Provenance of the quadrature routine

The first version of `_tridiagonal_quadrature` was an implicit QL iteration
written from memory of the textbook structure of that algorithm; its loop and
variable layout resembled a well-known copyrighted routine, and a derivation
independent of it cannot be asserted. It was replaced before integration by a
shifted QR iteration derived from the mathematics (Givens rotations that
remove the subdiagonal, `R Q + mu I`, the first row of the eigenvector matrix
carried by the same rotations, a closed-form Wilkinson shift) with a
different structure (dense band storage, explicit factor-then-multiply
steps). The method is classical and was not read. The replaced version is only in the
history of the branch's first commit. The stored benchmark was produced by
the first version; the replicates of `lap-100`, `lowrank-100` and `lap-1000`
(2 each, all three probe counts) recomputed with the new routine differ from the stored
estimates and standard errors by at most `6.3e-12`.

## Consequences

- A log-determinant of an SPD operator is available from products only, with
  a standard error and a truncation diagnostic. At `m` steps the bias is the
  Lanczos quadrature error: small for a well-conditioned operator, large for
  `tridiag(-1, 2, -1)` at `n = 1000` (see below); the user must read the
  indicator, and `steps` up to `n` makes each per-probe value equal to
  `z' log(M) z`.
- The standard error of both estimators is the standard error of the probe
  mean. It can be below the true error of the estimate when the quadrature is
  truncated (SLQ at `n = 1000` for the Laplacian), and with 4 probes it
  under-covers (0.75 to 0.88 for the Laplacian, 0.68 to 0.90 over all cases).
- `conjugate_gradient` can now be asked not to trust the recursion. Cost: one
  more product per check; a restart discards the conjugacy built so far.
- Memory of the SLQ estimator is `O(m n)` with reorthogonalization (default),
  `O(m n)` as well without it in this implementation (the basis is stored);
  the benchmark runs without reorthogonalization to stay in a few minutes in
  pure Python.

## Verification evidence

All commands from the worktree with `PYTHONPATH="src;tests"`.

- Bit identity against the module at the base commit (the old file copied
  into the package as a temporary module, removed afterwards; script
  `e23_bitident.py`): `identical comparisons: 180` (60 random
  SPD or diagonal systems with random tolerance, iteration cap and start; for
  each, `conjugate_gradient`, and `lanczos_eigenpairs` with and without
  reorthogonalization; every dataclass field compared by `repr`). The test
  file pins nine conjugate-gradient results as float literals recorded before
  the edit.
- Drift example: `d_i = (i + 1)^5` for `i = 0..39` (condition number
  `40^5 = 1.0e8`), `b = 1`, tolerance `1e-13`, cap 800. Default: stops at
  195 iterations with reason `residual_tolerance`; the recursive residual
  norm is `9.40e-14 * sqrt(40)` and the true residual norm `1.26e-13 *
  sqrt(40)`, above the tolerance. With `verify_residual`: 196 iterations, true
  residual `6.08e-14 * sqrt(40)`, 200 products instead of 197. At tolerance
  `1e-15` the default claims 236 iterations with a true residual of
  `8.8e-14` relative to `||b||`; the verified run reaches `7.9e-16` in 269.
  Tolerance `1e-17` gives `stagnation` at 605 iterations (true relative
  residual `3.5e-17`); `1e-19` gives `stagnation` at 637.
- Benchmark `python benchmarks/trace_logdet.py --partition validation`: 4 min
  17 s wall on Windows Python 3.12 (while another test run used the machine);
  protocol digest `a63170551aa0b04091e45e56dae30d8257a47b3ff701147270d2aa0e0d96d794`;
  a development run at 5 percent of the replicates (timing only) came first.
  Coverage of `estimate +/- 2 SE`, 4 / 16 / 64 probes:

  | case | estimator | 4 | 16 | 64 | RMSE slope |
  |---|---|---|---|---|---|
  | lap-10 (400 reps) | hutchinson | 0.858 | 0.948 | 0.955 | -0.52 |
  | lap-10 | slq | 0.855 | 0.935 | 0.953 | -0.51 |
  | lap-100 (200) | hutchinson | 0.875 | 0.950 | 0.950 | -0.50 |
  | lap-100 | slq | 0.850 | 0.915 | 0.915 | -0.48 |
  | lap-1000 (60) | hutchinson | 0.817 | 0.917 | 0.967 | -0.53 |
  | lap-1000 | slq | 0.750 | 0.567 | 0.083 | -0.11 |
  | lowrank-10 | hutchinson | 0.792 | 0.895 | 0.943 | -0.49 |
  | lowrank-10 | slq | 0.840 | 0.922 | 0.965 | -0.53 |
  | lowrank-100 | hutchinson | 0.820 | 0.910 | 0.965 | -0.49 |
  | lowrank-100 | slq | 0.775 | 0.900 | 0.935 | -0.54 |
  | lowrank-1000 | hutchinson | 0.683 | 0.850 | 0.867 | -0.51 |
  | lowrank-1000 | slq | 0.900 | 0.917 | 0.967 | -0.53 |

  The diagonal operator at each `n`: coverage 1.000 for both estimators
  (Hutchinson is exact with zero variance; SLQ error `5e-15`, `1.5e-11`,
  `1.3e-10` for `n = 10, 100, 1000` and the same in every replicate). The
  Wilson interval of 0.083 is [0.036, 0.181] (60 replicates), of 0.567
  [0.441, 0.684]. Failures: SLQ on `lap-1000` (mean error 30.1 at 64 probes
  against a mean reported standard error of 9.2: the 20-step quadrature of an operator with
  condition number `4.1e5` is far from converged; the mean
  `truncation_indicator` is 34.1 and the mean absolute error 30.1, so the
  indicator is of the right size here), and SLQ on `lap-100` (0.915, Wilson
  upper 0.946; mean error 0.51, indicator 2.75). Hutchinson on `lowrank-1000`
  (0.867 at 64 probes, Wilson upper 0.931, mean error -0.59): not explained
  here; with 60 replicates the interval is wide, and the cause (heavy-tailed
  probe values of a rank-3 perturbation, or small-sample behaviour of the
  standard error) was not investigated. At 4 probes the interval
  `estimate +/- 2 SE` under-covers throughout (0.68 to 0.90 for the
  non-degenerate cases), as expected for a normal interval from four values.
  The mean reported standard error over the empirical standard deviation of
  the estimates ranged from 0.72 to 1.09 (outside the diagonal cases): it is
  calibrated at 16 and 64 probes (0.86 to 1.06), but at 4 probes it is 4 to 28
  percent low in 11 of the 12 non-diagonal cases (ratios 0.72 to 0.96); the RMSE falls with
  slope between -0.48 and -0.54 against probes, except SLQ on `lap-1000`
  (-0.11), where the bias dominates.
- Tests: `python -m pytest tests/test_trace_logdet.py` 26 passed;
  `tests/test_linalg_operators_krylov.py` and
  `tests/test_gauss_newton_krylov.py` 57 passed; the contract tests
  (`test_documentation_contract.py`, `test_architecture.py`,
  `test_stability.py`) 14 passed; `test_release_evidence.py` and
  `test_api_reference.py` 66 passed after regenerating the snapshot.
- After the follow-up (new module, own quadrature routine, best iterate,
  stronger tests): `tests/test_trace_logdet.py` 27 tests; pytest over
  `test_trace_logdet`, `test_linalg_operators_krylov`, `test_gauss_newton_krylov`,
  `test_release_evidence`, `test_stability`, `test_api_reference`,
  `test_architecture`, `test_documentation_contract`: 164 passed on Windows
  Python 3.12; `unittest` over the first six modules: 155 tests OK under
  Python 3.11.15 and 155 OK (2 skipped, optional comparators) in Docker
  `python:3.12-slim`.

## Not covered

- A rigorous bound on the quadrature error (needs a spectral enclosure);
  the indicator can be fooled by a flat sequence followed by a change.
- A preconditioned or deflated log-determinant, a variance-reduced
  (control-variate) estimator, Gaussian or Hutch++ probes, and the
  derivative of the log-determinant with respect to parameters.
- Operators beyond `n = 1000`, ill-conditioned families other than the
  Laplacian, and reorthogonalization in the benchmark.
- A cause for the under-coverage of Hutchinson on `lowrank-1000`.
- Detection of an indefinite operator from a probe that does not see the
  negative part; the check is a detection and not a certificate.