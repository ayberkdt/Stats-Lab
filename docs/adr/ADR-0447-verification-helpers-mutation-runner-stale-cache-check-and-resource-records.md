# ADR-0447: Verification helpers: mutation runner, stale-cache check and resource records

- Status: Accepted (one new tool, one new experimental module, one appended
  test helper; one defect fixed in `EllipticDiffusion1D`, see Consequences)
- Date: 2026-12-05

## Context

Document 12 asks for negative controls that are shown to fail on a mutant
(MR-12-04), stale-cache and invalidation checks (MR-12-05) and records of
timing, memory and process RSS with the measuring method (MR-12-07). What
existed at the base:

- `tests/oracle_mutations.py` replaces whole functions in memory with
  `unittest.mock` for the oracle registry. It cannot express a flipped sign
  inside a function body, which is what earlier reviews used as negative
  controls (kept in notes, run by hand).
- `numerics.autodiff.cache.EvaluationContext` and the cached linearization
  of `inverse.benchmarks.orbit` (one real defect fixed with
  `LinearizationCacheTest`); other caches found by search:
  `inverse.forward.elliptic.EllipticDiffusion1D`, `pde_models_2d`, `ode_models`.
- `tracemalloc` is used ad hoc in several test files; no module reads process
  RSS, and `numerics.benchmark.profiles` holds performance profiles only (no
  measurement).
- `core.evidence_records` offers `canonical_json` and `sha256_digest`.

## Decision

1. **`tools/mutation_check.py`** (standard library only). A `Mutant` is one
   exact text replacement in one file below `src/`, with the unittest ids that
   must fail. `check_mutants` copies `src/` once to a temporary directory,
   verifies by a probe that a fresh interpreter imports `uncertis` from the
   copy, runs every distinct test set unmutated (baseline; a failing baseline
   gives the verdict `error`, since a kill would prove nothing), then applies
   each mutant to the copy, runs the tests against it and restores the file.
   Verdicts: `killed`, `survived`, `invalid` (anchor absent or repeated, or the
   file does not compile) and `error` (tests did not load, timeout). The
   source tree is never edited; `tree_digest` (SHA-256 over sorted relative
   names and bytes, bytecode skipped) is compared before and after. Line
   endings of the file are kept (a CRLF checkout takes an LF anchor). Bytecode
   goes to `PYTHONPYCACHEPREFIX` beside the copy, and each write of the mutated
   file gets a distinct whole-second modification time, because a `.pyc` is
   validated by size and second-resolution mtime and a flipped sign has the
   same size. It complements `oracle_mutations.py`; it does not replace it.
   Eight mutants are listed (origin in brackets): SAGA running-mean update sign,
   SAGA table stores the negated gradient, SAGA difference reversed, SVRG
   correction sign (ADR-0437 reviews); evaluation-context `set_key` keeps
   entries (ADR-0432); orbit linearization cache key ignores
   `steps_per_interval` (ADR-0393); unknown external status maps to
   `converged` (ADR-0432); L-BFGS two-loop coefficient sign.
2. **Stale-cache check**, appended to `tests/linalg_helpers.py`:
   `stale_cache_check(build, observe, mutate)` builds an object, warms and hits
   its cache, mutates it, observes again, and compares with a fresh object that
   received the same mutation; it refuses (`VacuousMutationError`) a mutation
   that does not change the fresh observation. `assert_cache_invalidated`
   raises on a stale result. It is applied to the evaluation context (state
   outside the key is invisible by design: reported, not hidden), to the orbit
   model (four public attributes) and to `EllipticDiffusion1D` (finding below).
3. **`uncertis.core.resource_records`** (experimental): `rss_snapshot`
   (Windows `K32GetProcessMemoryInfo` through `ctypes`: working set and peak
   working set; Linux `VmRSS` and `VmHWM`, fallback `getrusage` peak; `None`
   with method `unavailable` otherwise, never zero), `measure_resources`
   (warmup, `repeats` timed runs without tracing with every time kept, median
   and spread, one extra run under `tracemalloc` whose peak is taken above the
   traced size at its start, RSS before, after and process peak) and the
   frozen `ResourceRecord` with a method string per quantity, a canonical JSON
   form and a SHA-256 digest through `evidence_records`. Tests assert only
   positivity, ordering and growth under a known allocation, never a time.
   The dense-versus-matrix-free guard of MR-12-07 already exists
   (`no_dense_guard`, ADR-0393) and is not duplicated.

No equation is evaluated; no new equation record or bibliography key (the
module cites `REF-PYTHON-DATAMODEL`; the tracemalloc and Windows API
documentation were not read here, and the behaviour is the one measured by the
tests).

## Consequences

- A mutant that survives is a finding about the tests, or an equivalent
  mutation; none of the eight survived.
- RSS is a whole-process, page-granular quantity; freed memory may stay
  resident, and the peak never decreases. The record says so.
- Cost: each mutant run is a subprocess (seconds on the reference machine);
  the full list runs in the slow tier (`UNCERTIS_SLOW=1`).
- Defect fixed in existing code, `inverse.forward.elliptic.EllipticDiffusion1D`
  (found by the stale-cache check, reproduced with a linearity oracle
  `u_(a,b) = a + (b - a) u_(0,1)` for no source). Two causes: the cached
  evaluation was keyed on `x` alone, and the boundary term of the sensor
  readings (non-zero for a sensor in the first or last half-cell, for example
  0.05 on four cells) was computed once in `__init__`. Assigning `boundary`
  after construction therefore gave wrong values with or without a warm cache,
  and `system` and `state` could disagree. The documented attributes `cells`,
  `length` and `sensors` were also assignable although `_h`, the source vector
  and the interpolation weights are built at construction. Fix: `boundary` is a
  validated property whose value is part of the cache key and whose term is
  computed at each `value` call; `cells`, `length` and `sensors` are read-only
  (assignment raises `AttributeError`). No code in `src/` or `tests/` assigned
  any of them. The numbers for an unchanged boundary are unchanged. The
  regression tests fail on the earlier module (15 failures).
- Same defect fixed in `inverse.forward.elliptic_2d.EllipticDiffusion2D`. The grid,
  the sensor operator and the right-hand side are built in `__init__`, and the
  cached evaluation holds the factorization of the chosen solver, yet `nx`,
  `ny`, `lengths`, `sensors`, `average_radius`, `solver` and `tolerance` were
  assignable. After a warm call, changing `solver` made `jvp` fail, changing
  `tolerance` returned the old state, and assigning `sensors`, `lengths` or
  `average_radius` gave wrong readings even before the first call. Fix: the
  seven attributes are read-only (assignment raises `AttributeError`); `solver`
  and `tolerance` are therefore fixed at construction and need no cache key,
  and `refined` rebuilds from the read-only values. No code in `src/` or
  `tests/` assigned any of them. For unchanged attributes the results are
  bitwise equal to the earlier module (57 cases: value, `jvp`, `vjp`, a
  repeated `value`, evaluation counts and linear iterations, both solvers,
  point and averaged sensors). The regression tests
  (`EllipticDiffusion2DAttributeTests`) fail on the earlier module (15
  failures) and pass on the new one.
- Not checked: the caches of `ode_models`.

## Verification evidence

Commands run at the repository root (base 9d3ca1af) with
`PYTHONPATH="src;tests"`.

- Independent review run at e7afa096 (test_verification_helpers,
  test_pde_models, test_hot_path_equivalence_wave4,
  test_case_b1_inverse_diffusion, test_reduced_functional, test_inverse_study,
  test_inverse_multifidelity, test_laplace_nonlinear): Windows Python 3.12, 265
  tests OK (10 skipped); Linux Python 3.11, 275 OK (12 skipped); Linux Python
  3.13, 275 OK (12 skipped). `tools/mutation_check.py` killed 8 of 8 mutants,
  exit code 0, source and tests tree unchanged.
- After the second review fixes (executed-test counting through a driver,
  read-only attributes of `EllipticDiffusion2D`), Windows Python 3.12 with
  `PYTHONPATH="src;tests"`: `test_verification_helpers`, `test_pde_models`,
  `test_pde_models_2d`, `test_hot_path_equivalence_wave4`,
  `test_case_b1_inverse_diffusion`, `test_reduced_functional`,
  `test_inverse_study`, `test_inverse_multifidelity`, `test_laplace_nonlinear`:
  299 passed, 11 skipped, 2149 subtests passed. Python 3.11.15 (`unittest`),
  four modules: 115 tests OK (3 skipped). The real-tree mutant test and the
  run of every mutant are in the slow tier (`UNCERTIS_SLOW=1`).
- `python tools/mutation_check.py`: all eight mutants `killed` (failing tests
  of the named set: 9, 8, 9, 12 of 39; 3 of 18; 1 of 4; 1 of 3; 2 of 4) and
  `source and tests tree unchanged: True` (SHA-256 prefix `e5f75634a16c555d`
  at the second review fixes).
  The synthetic repository gives every verdict (killed, survived, invalid for
  an absent anchor and for a non-compiling mutant, error for tests that do not
  load, error for every mutant of a test set that fails unmutated).
- Resource records: on Windows the RSS of the process rises by more than half
  of a held 64 MiB allocation of touched pages; the `/proc/self/status` reader
  is tested on a mocked file on every platform and its Linux run is left to CI.
- `tests/test_documentation_contract.py`, `test_architecture.py`,
  `test_stability.py`, `test_api_reference.py`, `test_math_reference.py`,
  `test_oracle_registry.py`: pass (the documentation contract rerun after the
  citation keys of the new module were added). `ruff check`, `ruff format
  --check` on the owned files and `mypy --strict` on the module and the tool:
  clean.
