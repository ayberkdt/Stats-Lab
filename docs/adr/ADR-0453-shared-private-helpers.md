# ADR-0453: Shared private helpers

- Status: Accepted (320 copies of 80 helper functions replaced by one definition each)
- Date: 2026-12-05

## Context

Modules of `uncertis` were written one at a time, and each brought its own
small helpers: an argument check (`_positive`, `_count`), a vector kernel
(`_dot`, `_norm`), a scalar function (`_logistic`, `_phi`). A scan of every
module-level function in `src/uncertis` grouped the functions whose syntax
trees are equal apart from the function name and the docstring (trees of at
least 12 nodes): 179 groups. The same helper was written up to 18 times
(`_dot`, compensated inner product), and two Gauss-Legendre rules were each
written twice. A fix to one copy did not reach the others.

## Decision

1. A group is consolidated when every member is an undecorated module-level
   function and every free name in it is a builtin, a standard-library
   import, a check from `core.validation` or the `Vector`/`Matrix` aliases.
   The 75 groups that fail this (most read a module global or call another
   library function) are left as they are, and so are two trivial groups (a
   digest helper whose one copy is a public name of `workflow.campaign`, and
   a number formatter).
2. Groups whose bodies differ only in local or parameter names were joined
   by hand after checking that no caller passes the differing names as
   keywords (for example the overflow-safe logistic function, written as
   `_logistic`, `_sigmoid` and `_expit` in 11 modules). Copies that differ
   in an error message, a tolerance or the handling of NaN are different
   functions and stay apart.
3. Each consolidated function lives in the deepest package that contains all
   its users:
   - helpers used across domains go to three private modules of `core`
     (layer 0, importable from everywhere): `core._checks` (argument checks,
     19 functions), `core._dense` (tuple vector and matrix kernels, 10) and
     `core._scalar` (scalar functions such as `logistic`, `normal_cdf`,
     `logsumexp`, 8);
   - helpers used inside one package go to a private `_shared` module of
     that package (30 modules, for example `measurement.estimation._shared`
     and `stats.inference.testing._shared`).
   The new names say what the function checks or computes
   (`positive_real`, `integer_at_least`, `symmetric_part`, `hypot_norm`).
4. A former copy is replaced by an import under its old name
   (`from uncertis.core._dense import dot as _dot`), so the body of the module
   that used it is unchanged. Modules that imported a helper from a sibling
   now import it from its new home, which keeps `mypy --strict` free of
   implicit re-exports. Nine copies that no module used are removed.
5. The equation registry entry that named a moved helper
   (`stats.inference.testing._shared.gauss_legendre_rule`, part of the
   non-central t distribution function) points at the new location; the
   math reference is regenerated.

## Consequences

- 320 function definitions become 80; `src` loses 5,853 lines and gains
  2,098 (the new modules and the import lines), 3,755 fewer in all. The public surface is unchanged: `docs/api-reference.md` and
  `docs/api-signatures.json` regenerate without a difference.
- A helper is corrected in one place. New modules should import a helper
  from `core._checks`, `core._dense`, `core._scalar` or their package's
  `_shared` module before writing their own.
- These modules are private: their names may change without a deprecation
  period.
- Near-copies that differ only in an error message remain; unifying the
  messages would change user-visible behaviour and is a separate decision.

## Verification

- `ruff check .` with the pinned ruff (0.16) and with 0.17: clean. `mypy`:
  no issues in 1,053 source files.
- `test_architecture`, `test_documentation_contract`,
  `test_math_infra_contracts`, `test_probstat_alias`, `test_math_reference`,
  the golden digests of `test_hot_path_equivalence` (waves 1, 5 and 6), the
  Krylov audit and the conformity tests: passed.
- Full suite on Windows (Python 3.12, pytest, 644 test files): 15,797
  passed, none failed. Full suite on Linux (`python:3.12-slim`, unittest):
  15,902 tests, OK (130 skipped).
