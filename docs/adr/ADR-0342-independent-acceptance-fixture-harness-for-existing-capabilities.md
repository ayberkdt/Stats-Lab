# ADR-0342: Independent acceptance-fixture harness for existing capabilities

- Status: Accepted
- Date: 2026-12-04

## Context

Ten analytically derived acceptance fixtures (AF-01, AF-02, AF-03, AF-05,
AF-06, AF-09, AF-10, AF-11, AF-14 and AF-15) describe targets that existing
public APIs should reproduce: an SPD factorisation, a shared-offset
covariance, repeated-measurement information, a linear Gaussian posterior,
streaming moments of data far from the origin, second-order Gaussian
quantities, an exhaustive allocation, a collision probability, a Gaussian
with a parameter-dependent variance and a FIR covariance. Expected values
taken from the code under test would prove nothing, so the producer of the
targets and the consumer that compares them must be separate, and the
producer must not depend on the library.

No literature source was read for this change; the library code was read to
find the APIs and their documented behaviour (tie-break order, search space,
default quadrature tolerance). Every target is derived in the producer
docstrings from definitions (determinants, Sherman-Morrison, Gaussian
posterior precision, the Rice density). No statistical method from the
literature is implemented under its name. Two classical tools are used and
labelled "classical, not read": the Gauss-Legendre iteration for pi (checked
through the AF-05 log-likelihood against the float formula to 1e-14) and the
Isserlis pairing identity (checked against closed forms; no reference key
exists for it). The off-centre isotropic collision target uses a Simpson sum
of the Rice radial density, an algorithm that shares nothing with the series
or polar integrals of the library.

## Decision

1. **Producer** `tests/engineering_oracles.py`: standard library only, no
   import of `uncertis`, NumPy or SciPy. Rational targets are `Fraction`;
   irrational targets are rounded once from 60-digit `decimal` values. Every
   fixture function verifies its own algebra with assertions. A registry
   `FIXTURES` maps the ten identifiers to producer functions.
2. **Consumer** `tests/test_engineering_acceptance_fixtures.py`: 74 tests (68
   fixture tests named `test_af_NN_...` and 6 meta-tests), comparing the existing APIs with the producer.
   Tolerance: relative 1e-12 of the target, exact where the inputs and results
   are exact binary numbers, four Monte Carlo standard errors with fixed seeds
   for simulated checks. NumPy and SciPy are optional comparators guarded by
   `importlib.util.find_spec`.
3. **Meta-tests**: the producer has no `uncertis` import by syntax tree, a
   clean interpreter that imports the producer and runs every fixture function
   loads no `uncertis` module, the registry is exactly the ten identifiers, each
   has a test carrying its identifier, and the documentation table
   `docs/research/engineering-acceptance-fixtures.md` lists AF-01 to AF-15
   once, with the five uncovered fixtures marked "not covered here".
4. **No library change.** No source module, public name or default changed;
   no equation record or reference key was added.
5. **Behaviour recorded, not changed.** `numerics.linalg.cholesky` and the dense
   backends read only the lower triangle (documented in the package docstring)
   and do not refuse an asymmetric matrix; a test documents this as current
   behaviour. `DenseCovariance` and `symmetrize` refuse it.

## Consequences

- A later change that makes `numerics.linalg.cholesky` refuse asymmetric input, or that
  alters any covered numerical result, is visible as a deliberate edit of a
  named test.
- The harness covers the dense route (AF-05) and the structured-covariance
  route (AF-02) only; the no-dense-path test guards the named dense entry
  points and bounds the order of every matrix given to the dense solvers, it
  is not a proof for code that builds a dense matrix by another route. The
  matrix-free, automatic-differentiation, accelerated-backend and
  maximum-a-posteriori routes for AF-05, the goal-oriented approximation of
  AF-09 and the PyDynamic comparison of AF-15 are not covered here.
- AF-04, AF-07, AF-08, AF-12 and AF-13 have no producer or consumer here; they
  need capabilities that other changes add.
- The producer is the sole source of truth for these targets; a refresh is an
  explicit edit with its derivation.

## Verification evidence

Commands run in the worktree on Python 3.12.1 (NumPy 2.2.6, SciPy 1.14.1) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_engineering_acceptance_fixtures.py -q -p no:cacheprovider`:
  74 passed, 58 subtests passed, 15.6 s.
- Python 3.11.15 (`python -m unittest test_engineering_acceptance_fixtures`,
  no NumPy or SciPy): 74 tests, OK, 2 skipped (the NumPy backend test and the
  SciPy comparator), 3.3 s.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py -q -p no:cacheprovider`:
  14 passed. `tests/test_measurement_fixture_coverage.py`: 5 passed.
- `python -m ruff check` and `python -m ruff format` on the two test files:
  all checks passed. No source file changed, so `mypy --strict` and the API
  reference generator were not needed.
- Target against computed values (producer, then API): AF-01 `ln 11`
  2.3978952727983707 equals `numerics.linalg.log_det_spd`; AF-02 `ln 17`
  2.833213344056216 equals `SourceGraphCovariance.log_det()`, variance of the
  mean 17/4 equals `combination_variance` 4.25; AF-10 best gain
  0.5787263943455215 against 0.5787263943455216 from
  `search_calibration_allocation`; AF-11 `-expm1(-0.005)`
  0.004987520807317686 against 0.004987520807317689 (relative 4.4e-16, from
  `chan_series_probability`); AF-05 log-likelihood at 0 -3.3871832107434003
  equals `MultivariateNormal.log_pdf` -3.3871832107434.
- Negative controls (all asserted): diagonal-only AF-02 covariance gives 5/4,
  not 17/4; independent noise in AF-05 gives mean 3/4, not 3/5; the naive
  `E[x^2] - E[x]^2` on the AF-06 data returns 0.0 against 5/4; dropping the
  covariance derivative in AF-14 gives information 1 and score 2 against 3
  and 5.

## Revision after review

The log-likelihood of AF-14 is now also checked off the fixture point (where
`ln det R` is not zero); the no-dense test also blocks `design_matrix` and
bounds the order of every matrix given to the dense helpers; the producer
derives the rejected count of the allocation search from a stated grid; the
AF-11 tolerances are 1e-12 for the series and 1e-10 for the quadrature
methods (their default stopping tolerance is 1e-11); the two Monte Carlo
checks of AF-09 and AF-11 are labelled producer self-checks.
