# ADR-0432: Common status vocabulary, evaluation cache and derivative capabilities

- Status: Accepted (three new experimental modules; no existing module changes)
- Date: 2026-12-05

## Context

Document 01 of the mathematical-infrastructure specification asks for a
common status list, an evaluation context that caches values and derivatives
at one immutable point, and a product provider with declared capabilities. The
audit of the first two waves (ledger rows MR-01-04, MR-01-06, MR-01-07,
MR-01-09) found: no shared status enumeration; no provider-level cache; no
record of which of the value, gradient, JVP, VJP and HVP a route supports and
whether its second derivative is exact. Fixture MI-05 (a deliberately wrong
transpose, a stale cache, a NaN callback) was covered for the Krylov routines
and the orbit model only.

Reused, not duplicated: `numerics.jacobian_vector_product`, `value_and_vjp`,
`value_and_hvp` (the forward and reverse drivers), `numerics.NonDifferentiableError`,
`numerics.linalg.adjoint_test` (its scale rule), and the status strings that
`KrylovResult.status` and the other result classes already use.

## Decision

1. **Vocabulary** (`core.solver_status`, EQ-STATUS-001). The fourteen
   statuses of document 01 as constants and the tuple `STATUSES`;
   `is_status`, `is_success` (only `converged`), `is_certified` (only
   `infeasible_certified` and `unbounded_certified`: a residual that meets a
   tolerance is not a global certificate), and `map_external_status(name,
   table)`: a name that the caller's table does not list, a non-string and a
   case or spelling variant map to `unsupported`; a table value outside the
   vocabulary is refused with `ValueError`. Nothing is guessed.
2. **Source audit** (`audit_status_strings`). A read-only syntax-tree scan of
   `.py` files (nothing is imported or edited) that lists string literals in
   the position of a status: `status=` keywords, assignments to `status` or
   `.status` (also tuple targets and both branches of a conditional),
   comparisons, fields and parameters with a string default, tables whose name
   contains `status`, and returns of a function called `status`. It does not
   see a status in a docstring, built at run time or passed through a
   variable (the `NLPResult` of `numerics.optimize.constrained.nlp`, whose statuses arrive
   through a variable, shows no literal). `audit_status_strings()` with no
   `modules` argument scans the whole tree (932 files at the base commit; 35
   hold a status literal). `tests/test_solver_status.py` pins a sample of 19
   base files (those with a vocabulary literal in a solver or result class;
   not every file with a status literal) and records their literals outside the
   vocabulary as an explicit expected dictionary, so later modules do not change
   it; a second test scans the whole tree and checks that the files outside
   the sample (for example `engineering/aerospace/combustion_instability.py`,
   `inverse/profile_extended.py`, `inverse/sbi_workflow.py`,
   `engineering/aerospace/entry.py`) are found. It is a list of findings, not fixes.
3. **Evaluation context** (`numerics.autodiff.cache`, EQ-EVALCACHE-001).
   `EvaluationKey(model_version, draw_id, fidelity, mesh, units, backend)` and
   `EvaluationContext`. An entry is keyed on `(kind, point bytes, direction
   bytes)` where bytes are the little-endian binary64 encoding (so `0.0` and
   `-0.0`, and a point one ulp away, are different points; an integer entry
   that a float cannot hold exactly is refused, so `2**53` and `2**53 + 1` can
   never share an entry). Key fields are compared with type and sign awareness
   (`1`, `True`, `1.0` differ; `0.0` and `-0.0` differ). A change of any
   key field (`set_key`, `update_key`) empties the cache; an `expected_key`
   that differs from the current key and a record from an old key
   (`check_fresh`) raise `StaleEvaluationError`: staleness is refused, never
   repaired silently. Counters keep `lookups`, `hits`, `misses`, `calls`,
   `failures`, `nonfinite`, `stores`, `evictions`, `invalidations` apart;
   `evaluate_joint` lets one call fill several kinds, so misses and calls
   differ. A result with a non-finite entry has status `nonfinite` and is not
   stored; a raising callback is counted and not stored; a joint result is
   validated for every requested kind before any kind is stored, and a
   malformed one is counted as a failure. A context belongs to the thread
   object that made it (compared by identity, not by thread identifier) (`ThreadOwnershipError` otherwise); `spawn()`
   copies only the immutable key. The cache cannot see state outside the key:
   a model that changes without a key change is served stale, and the test
   shows this on purpose.
4. **Product provider** (`numerics.autodiff.capabilities`,
   EQ-DERIVCAP-001). `ProductProvider` wraps optional callbacks for value,
   gradient, JVP, VJP and HVP and declares `capabilities`, the `sources` of each
   (`analytic`, `autodiff`, `finite_difference`) and a `second_derivative`
   label (`exact`, `approximated`, `unavailable`) that must be declared when
   an HVP is given; a callback without a `sources` entry is labelled
   `declared_by_caller` (never guessed `analytic`), an entry without a callback
   is refused, and an HVP whose source is `finite_difference` cannot be
   declared `exact`. Each provider's cache kind carries a unique serial, so
   providers that share a context, even with equal names, never see each
   other's entries (two providers on one context therefore do not share a
   value either). `check` lists, `require` raises `CapabilityError` with a
   reason code: `not_declared`, `needs_scalar_function` (gradient and HVP of a
   vector model), `second_derivative_unavailable`. Calls return a
   `ProductEvaluation` whose status is `converged`, `nonfinite` (NaN or
   infinity), `invalid_structure` (wrong output length) or
   `nondifferentiable` (the AD driver reported a kink); input errors (wrong
   length or non-finite arguments) are exceptions. `dot_test` checks `<w, J v>`
   against `<J' w, v>` with the scale `||J v|| ||w|| + ||v|| ||J' w||` after
   normalising `v` and `w` to unit length (a zero vector is refused; a
   non-finite scale is `nonfinite`, never a vacuous pass), and
   `symmetry_test` checks an HVP the same way. `autodiff_provider` wraps the library's
   drivers (second derivative `exact` for the program run). Finite differences
   exist only through `finite_difference_provider(..., products=...)`, whose
   `products` argument has no default; its products are labelled
   `finite_difference` and its HVP (a central difference of an exact gradient
   callback) `approximated`. A provider never computes a missing product by
   itself.
5. **Names.** `numerics` already exports `DotTestResult` (ADR-0422); the new
   record is `ProductPairCheck`. No other new public name was found in any
   `__init__.py` (grep before the edit).

## Consequences

- The dot test checks a pair, not the pair against the model: a JVP and a VJP
  from the same wrong Jacobian pass it (EQ-DERIVCAP-001); a Taylor scan of the
  value is still needed.
- The audit of the pinned sample lists these literals outside the
  vocabulary; the whole tree has more (44 distinct literals outside the
  vocabulary in 35 files at the base commit; see the notes). Findings for the
  ledger, none fixed: `""` (default of
  `GMRESResult.status`), `ambiguous` and `inconsistent` (constraint analysis in
  `numerics/linalg/kkt.py`, `numerics/optimize/convex/equality_qp.py`, `numerics/optimize/convex/inequality_qp.py`),
  `early_stop`, `unbounded`, `optimal` (internal outcome labels of
  `qp_active_set`), `full_row_rank` and `redundant_consistent`
  (`numerics/linalg/kkt.py` analysis labels), and `iterative`, `minimum_norm`,
  `not_converged`, `optimal`, `unique` (`inverse/linear_problem.py`, whose
  `status` is a classification, not a vocabulary status). Some of these name a
  property of the data rather than an outcome; the audit cannot tell which.
- `numerics.linalg.adjoint_test` has the same rule as the first version of `dot_test`: a
  zero scale (including an underflow) counts as a pass. It was not edited here
  (open finding); the new `dot_test` normalises its vectors and refuses zero ones.
- `numerics` routes that return NaN without refusal (ledger finding) are not
  changed; the provider reports them as `nonfinite`.
- Not done: no existing result class was migrated to the constants, no
  optional adapter was added, and no backend or dtype rule was declared.

## Verification evidence

Commands run at the repository root (base 9c55d815) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_solver_status.py tests/test_evaluation_cache.py
  tests/test_derivative_capabilities.py`: 60 passed (Python 3.12.1); the same
  modules under `python -m unittest` on Python 3.11.15: see the notes.
- Negative controls (kept out of the commit, see the package notes): a dot
  error forced to zero, a `set_key` that keeps the entries, an unknown
  external name mapped to `converged` and a NaN treated as finite each fail
  tests.
- `ruff check`, `ruff format --check` on the new files; `mypy --strict` on the
  three modules.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py` and `tests/test_oracle_registry.py` pass; the
  API reference, signature snapshot and math reference were regenerated.
