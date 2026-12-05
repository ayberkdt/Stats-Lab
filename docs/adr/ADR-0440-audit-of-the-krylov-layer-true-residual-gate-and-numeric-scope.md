# ADR-0440: Audit of the Krylov layer: success on the recomputed residual, breakdown instead of exceptions, a stated numeric scope

- Status: Accepted (changes to existing stable API are limited to result labels
  that overstated success, exceptions turned into `breakdown`, and inputs that
  were read wrongly; one new keyword-only option with a default that preserves
  every count; one caller in `inverse` adapted)
- Date: 2026-12-05

## Context

`numerics/linalg/krylov.py` holds the oldest solver and spectral routines of the
package: `cgls`, `lsqr`, `lsmr`, `conjugate_gradient` (with the preconditioned
form), `power_iteration`, `normwise_backward_error`, `lanczos_eigenpairs`,
`hutchinson_trace` and `randomized_svd`. The requirement rows MR-03-10, MR-03-11,
MR-03-14, MR-03-17 and MR-01-11 were marked "proposed" or "partial" because the
older routines were not re-audited when `gmres` and the preconditioned `minres`
received their true-residual rules. This record audits every routine in the
file against the contracts of document 03 and document 01:

- MR-03-14: success only on a residual recomputed from the returned iterate;
- MR-03-17: a zero or non-finite denominator with a nonzero residual is never
  success;
- MR-03-10: full reorthogonalization where Lanczos claims it;
- MR-01-11: a declared binary64 scope with a stated, tested rule for other
  input types.

## Decision

Everything below is in `src/uncertis/numerics/linalg/krylov.py`, except decision 8 (one
caller in `src/uncertis/inverse/forward/laws.py`). `_setup` is shared with
`gmres`, `minres` and `minres_qlp`, so decision 4 also changes those three.

1. **Success on the recomputed residual (MR-03-14).** `_finish` already
   recomputed `||b - A x||` once at the end (one counted product) but only
   reported it. A `"residual_tolerance"` stop is now kept only when that
   recomputed norm is at most `10 x` the stopping threshold; otherwise the reason
   is `"true_residual_check"` (`converged = False`, `status = "breakdown"`, the
   label `minres` already uses). The factor 10 and the rule are those of
   `numerics.linalg.minres` (`_TRUE_SLACK`). Thresholds: `tol ||b||` for `conjugate_gradient`
   and `residual_tolerance ||b||` for `cgls`; `btol ||b|| + atol ||A|| ||x - x0||`
   for `lsqr` and `lsmr` (with the recursion's own `||A||` estimate). The bound is
   `max(threshold, 4 eps (||b|| + ||A x||))`, a rounding floor from the product
   `_finish` already has, so a zero or rounding-level threshold (the idiom
   `residual_tolerance=0.0` of several `inverse` callers) does not demote a
   residual that is rounding noise. No operator application is added, so every
   count of a run that is not demoted is unchanged.
2. **Normal-residual stops (opt-in).** A `"normal_tolerance"` stop of the
   least-squares routines cannot be recomputed without one forward and one
   transpose product, and the frozen reference tests compare counts bit for bit.
   `cgls`, `lsqr` and `lsmr` therefore get the keyword-only
   `verify_normal_residual=False`: with it, `s = A'(b - A x) - damp^2 x` is
   recomputed from the final iterate (counted), the stop is kept only if
   `||s||` is at most `10 ntol ||s_0||` (CGLS) or `10 atol ||A|| ||r_aug||`
   (LSQR, LSMR, recomputed augmented residual), and `normal_residual_norm` is
   then the recomputed value. The default is unchanged; this is stated as the
   remaining partial part of MR-03-14.
3. **Breakdown, not an exception (MR-03-17).** The iteration loops of the four
   solvers catch `ZeroDivisionError` and `OverflowError` raised by the recurrence's
   own arithmetic and end with `"breakdown"` (`conjugate_gradient` with
   `raise_on_breakdown=True` raises `ValueError` instead, as documented for its
   other breakdowns); the same errors raised by a callback, an operator or a
   preconditioner propagate (the handler walks the whole traceback and
   re-raises when any frame belongs to another module, so krylov code that a user
   operator runs in turn is foreign too; a C callback without a Python frame cannot
   be told from the solver's own arithmetic); `lsqr` and `lsmr` also stop with `"breakdown"` when the
   augmented residual, the normal residual or the operator-norm estimate is not
   finite. A non-positive or non-finite curvature or denominator already
   ended `conjugate_gradient` and `cgls` with `"breakdown"` (tested: `diag(1,-1)`,
   the zero operator). `cgls` no longer declares `"exact"` when `A'r_0`
   underflowed to zero while `r_0` is not zero (for any residual size: it tests `A'` on
   the unit residual, one counted transpose product, only when `A'r_0` is exactly
   zero and `||r_0||` is positive, and ends with `"breakdown"` if that is not zero). Not
   guaranteed: beyond about `1e-150` to `1e150` a non-finite value inside a dot
   product or an operator input still raises `ValueError` (the finiteness checks of
   the dtype rule), and an operator scaled far from one is outside the supported
   range (`cgls` breaks down beyond roughly `1e+-30`; see the findings).
4. **Numeric scope (MR-01-11).** Stated in the module docstring and tested
   (`tests/test_krylov_audit.py::DtypeRuleTests`). Everything is binary64:
   sequences of `int`, `bool`, `Fraction` and of NumPy integer or floating
   scalars and arrays (including `float32` and `float16`, which widen exactly) are
   converted entrywise by `float()`; results are Python floats. Text (`"1.5"`,
   a bare string, bytes) and complex numbers (including NumPy complex arrays)
   raise `TypeError`; `float()` accepted the strings and dropped the imaginary
   part of NumPy complex values with a warning. NaN and infinities, also in an
   operator output, raise `ValueError` (`operators._vector`, unchanged); an
   integer beyond binary64 raises `OverflowError`. The refusal of text and complex
   input is in `_setup` and therefore also changes `gmres`, `minres` and
   `minres_qlp`: all seven solvers raise `TypeError` for `["1","2"]`, `"12"` and a
   NumPy complex array (tested for the four solvers of this module; the other three
   share the helper). A lower-precision operator is
   the caller's choice; decision 1 refuses a success it cannot support
   (fixture below).
5. **Range extremes.** The dense eigensolver of `lanczos_eigenpairs` and the
   dense QR and SVD of `randomized_svd` square their entries. Operators with
   entries beyond `[1e-100, 1e100]` are rescaled by a power of two (exact, the
   exponent capped at 1023 so that entries in the top binade work) and the values
   scaled back; inside the band nothing changes bit for bit. Subnormal entries
   lose digits in the base and here.
6. **Documentation corrections.** `initial` with `damping > 0` in `lsqr` and
   `lsmr` damps `x - x_0`, not `x` (finding below); the docstrings of the
   result and of the stop reasons say so.
7. **Stability label.** `numerics.linalg.krylov` keeps the package label `stable`. Reason:
   it is existing public API (exported from `uncertis.numerics.linalg`, used by
   `gmres`, `minres`, `kkt`, `incomplete_factorization`, `inverse`, `measurement.design`),
   all signatures stay compatible (one new keyword-only argument with a
   default), and the changed outcomes are listed under Consequences; every one
   replaces a wrong answer or an exception by an honest non-success. Downgrading would punish
   callers for a fix. Tested: `package_stability("linalg.krylov") == "stable"`.

8. **Caller.** `inverse.forward.laws.maximum_likelihood_linear` asks `lsqr`
   for `atol = btol = 1e-13` on whitened Newton systems whose operator norm
   estimate reaches `4.7e8` (large weights); the residual attainable in rounding
   arithmetic there is about `1e-8`, so the recursive estimate "met" a tolerance
   the iterate does not, and with decision 1 the run was refused and the outer fit
   reported `linear_solve_failed` (in 4 of the 7 cases of `poisson_image_benchmark`
   that were run: `(16, seed=2)`, `(16, width=0.04, exposure=1.0)`, `(32, seed=3)`,
   `(24, seed=4, exposure=5.0)`). The caller now accepts a `true_residual_check`
   stop when the recomputed residual is at most `1e-8 ||rhs||`, the accuracy a
   Newton direction needs (the outer method re-checks the decrement and the
   objective). The accepted iterate is the very one the base used, so the fits are
   bit-identical to the base (same iterations, estimate and log-likelihood in all
   seven cases). Raising the tolerance instead did not help (`1e-10` and `1e-11`
   still fail in 2 to 3 cases, one case needs 40 iterations). Other callers with
   very tight tolerances were checked by the caller test modules (`inverse.linear.iterative`
   uses `1e-14` with `cgls`; the callers with `residual_tolerance=0.0` are
   covered by the rounding floor).

## Defects fixed in existing code (each with a test that fails before the fix)

| Defect (base 9d3ca1af) | Reproducer | Test |
|---|---|---|
| `conjugate_gradient` reports `converged=True`, reason `residual_tolerance`, while the returned iterate has true residual about 88 times the threshold | `diag(i^5)`, `n = 40`, `b = 1`, `tolerance = 1e-15`: recursive `4.5e-15`, threshold `6.3e-15`, true `5.6e-13` | `TrueResidualGateTests.test_cg_recursive_residual_that_drifted_is_not_success` |
| Every solver claims `residual_tolerance` with a float32-rounded operator at `1e-12` | path Laplacian `n = 12` through a float32 rounding operator | `...test_single_precision_operator_never_reports_a_false_success` |
| `lsqr`, `lsmr` stop with `converged=True` and a wrong solution for `b` scaled by `1e-200` (`x = (0.30, 0.35)` instead of `(0.0909, 0.636)`: squares underflow to zero); `lsqr` at `1e+160` stops on `normal_tolerance` with a wrong `x` (overflow of the operator-norm estimate); `lsmr` at `1e+160` raises `OverflowError` | `[[4,1],[1,3]]`, `b = (1,2) s` | `ZeroDenominatorTests.test_extreme_scales_end_without_exception_or_false_success` |
| `conjugate_gradient` raises `ZeroDivisionError` when the squared residual underflows; the base also raises it from `lsmr` and `cgls` at extreme scales | `[[1e150,0],[0,1e150]]`, `b = 1e-200 (1,1)` | `ReviewFixTests.test_own_arithmetic_breakdown_where_the_base_raised` |
| `cgls` declares `"exact"` (`converged=True`, `x = 0`) when `A'r_0` underflows | `A = 1e-200 [[4,1],[1,3],[1,1]]`, `b = 1e-200 (1,2,1)` | `ReviewFixTests.test_cgls_underflowed_normal_residual_is_not_exact` |
| `lanczos_eigenpairs` returns wrong values silently at operator scale `1e-300` (`[3.71, 2.57, 2.20, 1.52]` for `[4,3,2,1]`, `breakdown=False`) and raises `OverflowError` at `1e300` | `diag(1,2,3,4) s` | `LanczosAuditTests.test_operator_scale_far_from_one` |
| `randomized_svd` returns singular values `0.0` silently at scale `1e-300` and `1e-200`, raises `ValueError` ("-inf + inf in fsum") at `1e200` | `diag(3,2,1) s` | `RandomizedSvdAuditTests.test_scale_far_from_one` |
| Text and NumPy complex vectors are read as real numbers | `b = ["1","2"]`, `b = "12"`, a complex64 array | `DtypeRuleTests.test_text_and_complex_are_refused`, `...test_numpy_complex_array_is_refused_not_truncated` |

The existing golden fingerprint `tests/test_trace_logdet.py::_CG_GOLDEN["diag5_tol1e-15"]`
pinned the first row (`residual_tolerance`, `True`); its stop reason and flag
changed to `true_residual_check` and `False`, every float and count unchanged.
Edits outside the owned files: that golden and the caller of decision 8
(`observation_laws.py`, regression test
`ReviewFixTests.test_maximum_likelihood_linear_converges_where_the_base_did`).
The base does raise `ZeroDivisionError` in `conjugate_gradient` (reproducer in the
table), so the handler is not only defensive.

## Open findings (not changed, with reasons)

- **Damping with a nonzero start.** `lsqr` and `lsmr` minimize
  `||b - A x||^2 + damp^2 ||x - x_0||^2` when `initial` is given, while the
  result fields (`augmented_residual_norm`, `normal_residual_norm`) are
  documented for `||x||`. For `A = [[1,0],[0,2],[1,1]]`, `b = (1,2,4)`, `damp = 1`,
  `x_0 = (5,5)` they stop on `normal_tolerance` at `(2.76, 1.71)` while the
  documented minimizer is `(22/17, 19/17)` (Fraction); `cgls` gets it right. The
  behaviour is bit-pinned by frozen reference copies in
  `tests/test_hot_path_equivalence*.py`, so it is not changed here; the opt-in
  `verify_normal_residual` refuses the run (`true_residual_check`), and the test
  pins both facts. A repair would transform the right-hand side to
  `[r_0; -damp x_0]` and needs those references re-recorded.
- **Normal-residual stops are unverified by default** (decision 2).
- **`converged=True` for `"condition_limit"`.** Kept for compatibility (the
  frozen references compare it); `status` is `"singular"`, tested.
- **`power_iteration.converged`** means the relative change of the estimate fell
  below the tolerance, not that the estimate is accurate: for `sigma_2/sigma_1 =
  0.99999` it stops after 5 steps with error `5.7e-7` against tolerance `1e-8`
  (pinned by a test). Operator scales below about `1e-154` underflow `A'A v`:
  the run ends `converged=False`.
- **`lsmr` condition estimate** is not scale-free: its running maximum includes
  the initial dummy `rhobar = 1`, so `A = 1e-3 [[4,1],[1,3]]` reports `415.7`
  where the unscaled matrix gives `1.90`, and `A = 1e-30 [[4,1],[1,3]]` stops on
  `"condition_limit"` (status `singular`, `converged=True`) at a wrong solution.
  The base is identical; the frozen references compare the field, so it is not
  changed here.
- **`cgls` at operator scale beyond about `1e+-30`** ends with `"breakdown"`
  (it squares `||A p||`).
- **`lanczos_eigenpairs.breakdown`** flags only an invariant subspace met before
  the last requested step; at the last step `residual_norms` near zero is the
  signal. Changing it would alter frozen digests.
- **`operators._vector`** (another module) still accepts text and truncates
  NumPy complex values; the guard of decision 4 sits in `krylov._setup` and
  covers the vectors of the seven solvers that share `_setup`.

## Fixtures

All with independent references; none imports the module for its expected value.

| Fixture | Reference | Test |
|---|---|---|
| MI-07 `[[4,1],[1,3]]`, `b = (1,2)`: `x = (1/11, 7/11)` | `Fraction`; CG, CGLS, LSQR, LSMR | `SpdFixtureTests.test_mi07_spd_system_against_fractions` |
| MI-10 rectangular: `x = (4/3, 7/3)`, residual nonzero, normal residual zero | normal equations in `Fraction` | `...test_mi10_rectangular_least_squares_against_fractions` |
| MI-08 zero curvature `diag(1,-1)` and the zero operator | hand derivation (`p'Ap = 0`) | `ZeroDenominatorTests.test_zero_curvature_is_breakdown` |
| Lanczos on the path Laplacian `n = 40`, `2 - 2 cos(k pi/(n+1))`; reported residuals equal recomputed ones | closed form; recomputed `||M y - theta y||` | `LanczosAuditTests.test_path_laplacian_spectrum_and_reported_residuals` |
| Loss of orthogonality: Strakos diagonal `n = 30`, `rho = 0.8`: defect `2e-16` with, `0.84` without | Gram matrix of the basis | `...test_loss_of_orthogonality_with_and_without_reorthogonalization` |
| Ghost Ritz values: top value duplicated without reorthogonalization, all 30 exact with | the diagonal is the spectrum | `...test_ghost_ritz_values_without_reorthogonalization` |
| Exact invariant subspace `diag(1,1,1,2,2,2,5,5)`: 3 steps, `breakdown`, no division by zero | hand derivation (3 distinct eigenvalues) | `...test_invariant_subspace_breakdown_without_division_by_zero` |
| Hutchinson unbiased: `E[z'Mz] = tr M` and `Var = 2(||M||_F^2 - sum M_ii^2)` over all `2^n` sign vectors, `n = 2..10` | `Fraction` enumeration | `HutchinsonAuditTests.test_exact_expectation_by_enumeration` |
| Hutchinson probes are +-1 with fair marginals (five-standard-error band, 2000 probes); estimate equals the exact mean of the recorded probes | recorded probes, `Fraction` | `...test_probes_are_rademacher_and_estimate_matches_exact_mean` |
| Randomized SVD with the gap `2 -> 0.01`, matrix `H1 diag(sigma) H2` from Householder reflectors | spectrum known by construction | `RandomizedSvdAuditTests.test_known_gap` |

## Consequences

- Complete list of changed outcomes: (1) a `residual_tolerance` stop whose
  recomputed residual exceeds ten times the threshold (and the rounding floor)
  becomes `true_residual_check` (`status = "breakdown"`); (2) `lsqr`/`lsmr` runs
  with a non-finite augmented residual, normal residual or norm estimate become
  `breakdown` (they were `normal_tolerance` or `residual_tolerance` successes at
  overflowed scales); (3) `ZeroDivisionError` and `OverflowError` of the
  recurrence's own arithmetic become `breakdown` (they were exceptions), and
  `conjugate_gradient(raise_on_breakdown=True)` raises `ValueError`; (4) text and
  complex input raises `TypeError` in all seven `_setup` solvers; (5) `cgls`
  `"exact"` on an underflowed `A'r_0` becomes `breakdown`; (6) `lanczos_eigenpairs`
  and `randomized_svd` give correct values where they were wrong or raised, outside
  `[1e-100, 1e100]`; (7) the `observation_laws` caller of decision 8 is adapted so
  that its results are unchanged. Runs outside these cases are unchanged bit for
  bit. Evidence: a differential of the base source against this one over 360
  runs of the four solvers (SPD, Hilbert and rectangular problems, tolerances
  `1e-6` to `1e-14`): 357 identical in every recorded field (stop reason, flag,
  solution bits, counts, recursive and true residual, iterations); the other 3 are
  `cg` runs at `1e-12` and `1e-14` demoted to `true_residual_check` with everything
  else identical. The frozen reference suites also pass, but they import the live
  `_finish` and `_setup`, so they do not prove this by themselves.
- `verify_normal_residual=True` costs one forward and one transpose product.
- Not covered: FGMRES, a certified operator-norm bound, forward-error bounds from
  a condition estimate, a repair of the damping-with-start behaviour.

## Verification evidence

Commands run at the repository root (base 9d3ca1af), `PYTHONPATH="src;tests"`,
Python 3.12.1 unless stated. The sources are classical, not read: Hestenes and
Stiefel (CG), Paige and Saunders (LSQR), Fong and Saunders (LSMR), Lanczos,
Hutchinson, Halko, Martinsson and Tropp (randomized SVD); the existing
reference keys are cited as before, no key was added.

- Baseline before any edit: `python -m pytest tests/test_linalg_operators_krylov.py
  tests/test_hot_path_equivalence_wave5.py tests/test_deflated_trace.py
  tests/test_trace_logdet.py tests/test_preconditioned_solves.py tests/test_solver_status.py
  tests/test_linalg_minres_preconditioned.py tests/test_linalg_gmres.py
  tests/test_math_infra_contracts.py`: 281 passed, 2 skipped (the skips are slow-tier tests).
- `python -m pytest tests/test_krylov_audit.py`: 38 passed, 111 subtests passed;
  under Python 3.11.15 (`python -m unittest test_krylov_audit`): 38 tests OK, 2 skipped
  (the NumPy tests, NumPy is absent there).
- Regression run over every test module that imports a routine of the file
  (`test_hot_path_equivalence.py`, `..._wave3.py`, `..._wave4.py`, `..._wave5.py`,
  `test_linalg_operators_krylov.py`, `test_preconditioned_solves.py`, `test_solver_status.py`,
  `test_linalg_minres_preconditioned.py`, `test_linalg_gmres.py`, `test_deflated_trace.py`,
  `test_trace_logdet.py`, `test_math_infra_contracts.py`, `test_incomplete_factorization.py`,
  `test_covariance_preconditioner.py`, `test_recorded_defect_repairs.py`,
  `test_kkt_equality_qp.py`, `test_operator_least_squares.py`, `test_gauss_newton_krylov.py`,
  `test_interior_point_sparse.py`, `test_minres_qlp.py`, `test_flexible_hybrid.py`,
  `test_goal_posterior.py`): 691 passed, 6 skipped, 1 failed, 10114 subtests passed; the one
  failure was the golden entry above. After its update `tests/test_trace_logdet.py`: 27 passed
  (and 27 under 3.11 together with the new module: 65 tests OK). The two bit-identity suites
  of the old routines (`test_hot_path_equivalence*.py`, frozen reference copies of `cgls`,
  `lsqr`, `lsmr`, `conjugate_gradient`, `power_iteration`, `lanczos_eigenpairs`,
  `hutchinson_trace`, `randomized_svd`) pass without change. The source edit after that run
  touched docstrings only; a second complete run could not finish because the machine was
  saturated by other work (killed after 66 s of CPU in 45 min of wall time), so the later
  state was re-checked on `test_krylov_audit.py`, `test_trace_logdet.py`,
  `test_api_reference.py` and `test_oracle_registry.py` (99 passed, 132 subtests passed),
  `test_math_reference.py` (8 passed) and `test_documentation_contract.py`,
  `test_architecture.py`, `test_stability.py` (14 passed).
- Negative controls (kept out of the commit), each applied to a scratch copy of `src/` and
  run on the new module with `-x`: gate disabled, no reorthogonalization passes, a probe
  with `P(+1) = 0.6`, Lanczos eigenvalues not scaled back, the sign of `damp^2 x` in the
  recomputed normal residual, randomized-SVD values not scaled back, the text check
  disabled: 7 of 7 killed. Against the base source (`git archive 9d3ca1af src`) the new
  module fails in the rows of the defect table.
- `python -m ruff check` and `python -m ruff format --check` on `src/uncertis/numerics/linalg/krylov.py`
  and `tests/test_krylov_audit.py`; `python -m mypy --strict src/uncertis/numerics/linalg/krylov.py`:
  no issues. `python tools/generate_api_signatures.py` regenerated the three changed signatures.

### Review-fix round (second commit)

Commands: `PYTHONPATH="src;tests" python -m pytest` over the 54 test modules that call the Krylov
layer (found by searching the tests for imports of the routines), split into 8 chunks run in parallel; every
chunk finished without failure: 206 passed/4 skipped/524 subtests, 192/1/758, 211/4/2244, 207/8/6489,
217/3/176, 243/4/83, 181/4/21, 169/5/88 (1626 passed, 33 skipped in total). A differential run of the
base and the new code over 360 cases gave 357 identical results; the 3 differences are the intended gate
and floor changes. `ruff check`, `ruff format --check` and `mypy --strict` are clean on the touched modules.
