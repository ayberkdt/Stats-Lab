# ADR-0454: Krylov solve results, the dtype rule of the operators, and the normal-residual stops

- Status: Accepted (additive properties on `KrylovResult`; complex numbers and,
  in the constructors, text refused by the operator layer; one rounding floor
  added to the opt-in normal-residual check; the default stops and the
  `converged` value of `condition_limit` are unchanged and the reasons are
  stated)
- Date: 2026-12-05

## Context

Three requirement rows were still `partial` after ADR-0440:

- MR-01-08: the Krylov results report `status`, counts and the true residual,
  but no residual scaled by the problem and no single product count.
- MR-01-11: the binary64 input rule was declared and tested for the Krylov
  layer, but `operators._vector` still parsed text and truncated NumPy complex
  values, and the operator constructors that use it did the same.
- MR-03-14: the default `normal_tolerance` stops of `cgls`, `lsqr` and `lsmr`
  were unverified, and `condition_limit` reports `converged=True` with status
  `singular`.

The frozen reference tests (`test_hot_path_equivalence`, `_wave3` to `_wave5`)
compare whole results, counts and error messages bit for bit, which limits what
may change by default. Each decision below says what the references allow.

## Decision

All changes are in `src/uncertis/numerics/linalg/krylov.py` and
`src/uncertis/numerics/linalg/operators.py`.

1. **Scaled residuals and product counts (MR-01-08) are properties, not
   fields.** `KrylovResult` gets `relative_residual_norm`
   (`true_residual_norm / residual_history[0]`, the recomputed residual over the
   initial residual, which is `||b - A x|| / ||b||` for the default start and
   `nan` when the initial residual is zero), `relative_normal_residual_norm`
   (`normal_residual_norm / normal_residual_history[0]`, the quantity that
   `normal_tolerance` of `cgls` refers to) and `operator_products`
   (`counts.forward + counts.transpose`). A new dataclass field was tried first:
   adding one field with a default made three frozen golden tests fail
   (`test_hot_path_equivalence_wave3 ... test_lsqr_end_to_end`,
   `_wave4 ... GoldenTests.test_operator_workloads`,
   `_wave5 ... GoldenTests.test_solver_workloads`), because their digests flatten
   every dataclass field. Properties derived from stored fields leave the stored
   result and the digests unchanged. The factor count of document 01 does not
   apply to a Krylov method, and the preconditioner application count stays on
   `PreconditionedKrylovResult` (ADR-0367). `gmres` and `minres_qlp` are other
   modules and are not changed.
2. **`KrylovResult.succeeded`** is `status == "converged"`. `converged` stays
   `True` for the stop `"condition_limit"` (status `"singular"`), as ADR-0385
   pinned it. By the rule of document 01 (a failed state never maps to success)
   that value is questionable, but the golden digest of
   `lsqr(dense, rhs, condition_limit=2.0)` contains the field: with
   `"condition_limit"` removed from the converged reasons, the wave-3 test
   `test_lsqr_end_to_end` fails. The field is therefore not changed; the new
   property is the flag that is `False` for `"singular"`, for every failed
   state and for an unknown stop reason.
3. **Dtype rule of the operators (MR-01-11).** `_vector` refuses complex numbers
   with `TypeError` instead of truncating them: a NumPy complex scalar or array
   (`numpy.complex128` is a subclass of `complex`, and `float()` of it only
   warns) is refused before `float` is called; a built-in `complex` is refused
   by `float` as before. Text (`str`, `bytes`) is refused with `TypeError` in
   the three constructors that take numbers (`DenseOperator`,
   `DiagonalOperator`, `Convolution1DOperator`) through a new keyword
   `allow_text=False` of `_vector` and a check of the container (iterating
   `bytes` yields integers). The applications (`matvec`, `rmatvec`, callback
   outputs) still convert numeric text such as `"1.0"` with `float`: the wave-5
   reference tests (`CountingOperatorTests`, the `foreign_*` and `scripted_*`
   cases) pin that, and a stricter default made 5,076 sub-tests fail. The rule
   is declared in the module text and the solvers refuse text in their data
   before any application (ADR-0440). Text that `float` cannot parse takes the
   old error path with its old cause, so the recorded error digests do not
   change.
4. **Default `normal_tolerance` stops (MR-03-14).** They stay the recursive
   stops: recomputing `A'(b - A x)` at the stop adds one transpose application
   and one forward application to every run that ends on `"normal_tolerance"`,
   and the frozen references compare counts. The verified stop remains the
   opt-in `verify_normal_residual=True` of ADR-0440. What the tests settle is
   where the default stop is not a true stop: (a) a single-precision operator
   (the recursion keeps shrinking while the recomputed residual cannot fall
   below the rounding of one product) and (b) `lsqr` and `lsmr` with a nonzero
   start and damping, which damp `x - x_0`, so the true normal residual at the
   stop is `-damp^2 x_0` (derived in the test). In both the opt-in check refuses
   the stop. For documentation, the module text of `krylov` names these cases.
5. **Rounding floor of the opt-in check (defect fixed).** The check compared the
   recomputed `||s||` with `10 ntol ||s_0||` (CGLS) or `10 atol ||A|| ||r_aug||`
   (LSQR, LSMR) and no floor, unlike the residual gate of ADR-0440. With
   `normal_tolerance=0` and a recursive normal residual of exactly zero (a
   3 x 2 system recorded in the test) the recomputed value is rounding noise
   (about 1e-16) and the check refused a true stop with
   `"true_residual_check"`. The bound is now `10 max(threshold, 4 eps ||A||
   (||b|| + ||A|| ||x||))`; `||A||` is the recursion's own estimate for LSQR and
   LSMR and, for CGLS, the lower bound `max ||A p|| / ||p||` over the steps
   (two dot products that were already computed are kept in variables; no
   arithmetic changes). For CGLS the floor is a heuristic, not a bound, because
   the norm used is a lower bound; it is then conservative (too small a floor
   refuses more stops, never fewer). For LSQR and LSMR the recursion's
   estimate `anorm` accumulates `alpha^2 + beta^2 + damp^2` over the `k` steps,
   so it is the Frobenius norm of the bidiagonal (augmented) matrix: at least its
   2-norm and at most `sqrt(k)` times it. The term `||A|| ||x||` of the floor is
   quadratic in that estimate, so the floor can be too large by a factor up to
   about `k`, which makes the opt-in check lenient there (it can accept a stop
   that a tighter floor would refuse). Only the opt-in path changes.

## Consequences

- Nothing stored in a result changes; no count of a default run changes; no
  frozen reference needed editing.
- The source of `gmres`, `minres` and `minres_qlp` is untouched, but the
  results of `gmres` (`GMRESResult`) and `minres_qlp` (`MinresQlpResult`)
  inherit `KrylovResult` and so the new properties. `gmres` records no
  normal residual (`normal_residual_history == ()`) and `minres_qlp` leaves the
  first entry `nan`; `relative_normal_residual_norm` is `nan` for both, and
  `relative_residual_norm` is `nan` for a result without a residual history
  (`InheritedResultTests`).
- Open, stated in the ledger rows: the counts of `gmres` and `minres_qlp` are
  their own; the application of numeric text by `matvec` and `rmatvec`
  is pinned by frozen references and is the remaining part of MR-01-11; the
  default `normal_tolerance` stop is verified only on demand, and
  `converged=True` for `"condition_limit"` is kept by a frozen digest.
- `DiagonalOperator` and `Convolution1DOperator` no longer convert with
  `float()` before `_vector`; errors for non-numbers are `TypeError` from
  `_vector` (before: the raw error of `float`, `ValueError` for text such as
  `"a"`). Input that was a real number is converted exactly as before.

## Verification

Commands run at the repository root (base 25052f56):

- `python -m pytest tests/test_krylov_results.py`: 22 tests, passed under Python
  3.12; `python -m unittest test_krylov_results test_krylov_audit` under Python
  3.11: 71 tests OK (3 skipped, NumPy tests).
- Expected values: exact `Fraction` residuals and normal residuals of the
  returned iterates (one CG step: `x = (1/4, 1/2)`, relative residual `1/4`),
  the closed form `||s|| = 5 sqrt(2)` of the damped start, an independent call
  counter, and a recorded 3 x 2 system whose exact normal residual is below
  1e-14.
- Mutants kept out of the commit, each killed by the new tests: the scale taken
  from the last history entry, `succeeded` returning `converged`, the floor set
  to zero (the old behaviour), `operator_products` counting forward products
  only, text allowed in the constructors, NumPy complex not refused.
- Frozen references: every `test_hot_path_equivalence*` module, `test_krylov_audit`,
  `test_documentation_contract`, `test_architecture` and the first twenty test
  modules that name `DenseOperator`: 631 passed, 8 skipped (slow tier), none
  changed.
- `ruff check` and `ruff format --check` (0.16 and 0.17) on the changed files:
  clean. `mypy src/uncertis`: no issues in 1,053 source files.
